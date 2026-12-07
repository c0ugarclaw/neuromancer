// src/device/cuda.rs
//
// NVIDIA-only engine. Matrix products go through cuBLAS; everything else is a
// small CUDA C kernel compiled at start-up with NVRTC. Tensors stay in GPU
// memory between operations.
//
// Enabled with `--features cuda`. Written for cudarc 0.19 (CudaContext /
// stream API), which supports CUDA 12.x and 13.x and loads the CUDA libraries
// at run time, so building does not need them on any link path.

use super::{mm_dims, AdamParams, BinOp, Buf, Engine, UnOp};
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use ndarray::{ArrayD, IxDyn};
use std::cell::{Ref, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type Cell = RefCell<CudaSlice<f32>>;

const NAMES: [&str; 10] = [
    "binary",
    "unary",
    "add_bias",
    "sum_rows",
    "sum_all",
    "broadcast",
    "xent_rows",
    "xent_grad",
    "sgd",
    "adam",
];

const KERNELS: &str = r#"
extern "C" __global__ void binary(float* out, const float* a, const float* b, int n, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], r;
    switch (op) {
        case 0: r = x + y; break;
        case 1: r = x - y; break;
        case 2: r = x * y; break;
        case 3: r = (y > 0.f) ? x : 0.f; break;
        case 4: r = x * y * (1.f - y); break;
        default: r = x * (1.f - y * y); break;
    }
    out[i] = r;
}

extern "C" __global__ void unary(float* out, const float* a, int n, int op, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], r;
    switch (op) {
        case 0: r = x * k; break;
        case 1: r = fmaxf(x, 0.f); break;
        case 2: r = 1.f / (1.f + expf(-x)); break;
        default: r = tanhf(x); break;
    }
    out[i] = r;
}

extern "C" __global__ void add_bias(float* out, const float* x, const float* bias, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] + bias[i % cols];
}

extern "C" __global__ void sum_rows(float* out, const float* g, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.f;
    for (int r = 0; r < rows; r++) s += g[r * cols + c];
    out[c] = s;
}

// Single block of 256 threads.
extern "C" __global__ void sum_all(float* out, const float* a, int n) {
    __shared__ float s[256];
    int t = threadIdx.x;
    float acc = 0.f;
    for (int i = t; i < n; i += 256) acc += a[i];
    s[t] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (t < st) s[t] += s[t + st];
        __syncthreads();
    }
    if (t == 0) out[0] = s[0];
}

extern "C" __global__ void broadcast(float* out, const float* s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = s[0];
}

extern "C" __global__ void xent_rows(float* probs, float* loss_rows, const float* logits,
                                     const float* labels, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = logits + r * cols;
    float mx = x[0];
    for (int j = 1; j < cols; j++) mx = fmaxf(mx, x[j]);
    float sum = 0.f;
    for (int j = 0; j < cols; j++) {
        float e = expf(x[j] - mx);
        probs[r * cols + j] = e;
        sum += e;
    }
    for (int j = 0; j < cols; j++) probs[r * cols + j] /= sum;
    int lab = (int)(labels[r] + 0.5f);
    lab = min(max(lab, 0), cols - 1);
    loss_rows[r] = -logf(fmaxf(probs[r * cols + lab], 1e-12f));
}

extern "C" __global__ void xent_grad(float* out, const float* probs, const float* labels,
                                     const float* g, int n, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = i / cols, j = i % cols;
    int lab = (int)(labels[r] + 0.5f);
    lab = min(max(lab, 0), cols - 1);
    float t = (j == lab) ? 1.f : 0.f;
    out[i] = (probs[i] - t) * g[0] / (float)rows;
}

extern "C" __global__ void sgd(float* w, const float* g, float* v, int n, float lr, float mu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (mu > 0.f) {
        v[i] = mu * v[i] + g[i];
        w[i] -= lr * v[i];
    } else {
        w[i] -= lr * g[i];
    }
}

// step = lr / bc1,  isbc2 = 1 / sqrt(bc2),  lrwd = lr * weight_decay
extern "C" __global__ void adam(float* w, const float* g, float* m, float* v, int n,
                                float step, float b1, float b2, float eps, float lrwd, float isbc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.f - b1) * gi;
    float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float wi = w[i];
    wi -= lrwd * wi;
    wi -= step * mi / (sqrtf(vi) * isbc2 + eps);
    w[i] = wi;
}
"#;

pub struct CudaEngine {
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, CudaFunction>,
    blas: Mutex<CudaBlas>,
    name: String,
}

fn cell(b: &Buf) -> &Cell {
    b.downcast::<Cell>()
}
fn get(b: &Buf) -> Ref<'_, CudaSlice<f32>> {
    cell(b).borrow()
}
fn wrap(shape: &[usize], s: CudaSlice<f32>) -> Buf {
    Buf::new(shape.to_vec(), RefCell::new(s))
}
fn cfg(n: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(n.max(1) as u32)
}

impl CudaEngine {
    /// None if there's no NVIDIA GPU / driver, the CUDA libraries can't be
    /// loaded, a kernel fails to compile, or the CPU self-test fails. The
    /// reason is printed so you can see why CUDA wasn't used.
    pub fn new() -> Option<CudaEngine> {
        // cudarc can panic (not just return an error) when a CUDA library is missing.
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(Self::try_new))
            .unwrap_or_else(|_| {
                Err("a CUDA library could not be loaded (see the panic message above)".into())
            });
        match attempt {
            Ok(engine) => Some(engine),
            Err(why) => {
                eprintln!("[neuromancer] CUDA unavailable: {why}. Trying the next backend.");
                None
            }
        }
    }

    fn try_new() -> Result<CudaEngine, String> {
        let ctx =
            CudaContext::new(0).map_err(|e| format!("no usable NVIDIA driver or device: {e:?}"))?;
        let stream = ctx.default_stream();

        let ptx = compile_ptx(KERNELS).map_err(|e| {
            format!(
                "NVRTC could not compile the kernels. Is the CUDA Toolkit installed and its \
                 DLL folder on PATH (CUDA 13 on Windows: the bin\\x64 folder)? {e:?}"
            )
        })?;
        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("loading the kernels failed: {e:?}"))?;

        let mut funcs = HashMap::new();
        for name in NAMES {
            let f = module
                .load_function(name)
                .map_err(|e| format!("kernel '{name}' not found: {e:?}"))?;
            funcs.insert(name, f);
        }

        let blas =
            CudaBlas::new(stream.clone()).map_err(|e| format!("cuBLAS failed to start: {e:?}"))?;

        let engine = CudaEngine {
            stream,
            funcs,
            blas: Mutex::new(blas),
            name: "GPU (NVIDIA) via CUDA (cuBLAS + NVRTC kernels)".to_string(),
        };
        if super::passes_self_test(&engine) {
            Ok(engine)
        } else {
            Err("the self-test against the CPU failed".to_string())
        }
    }

    fn f(&self, name: &str) -> &CudaFunction {
        self.funcs
            .get(name)
            .unwrap_or_else(|| panic!("missing CUDA kernel '{name}'"))
    }

    fn new_out(&self, shape: &[usize]) -> CudaSlice<f32> {
        let n: usize = shape.iter().product();
        self.stream
            .alloc_zeros::<f32>(n.max(1))
            .expect("CUDA allocation failed")
    }
}

impl Engine for CudaEngine {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn upload(&self, a: &ArrayD<f32>) -> Buf {
        let v: Vec<f32> = a.iter().copied().collect();
        let s = self
            .stream
            .clone_htod(v.as_slice())
            .expect("CUDA upload failed");
        wrap(a.shape(), s)
    }

    fn download(&self, b: &Buf) -> ArrayD<f32> {
        self.stream.synchronize().expect("CUDA synchronize failed");
        let v = self
            .stream
            .clone_dtoh(&*get(b))
            .expect("CUDA download failed");
        ArrayD::from_shape_vec(IxDyn(&b.shape), v).unwrap()
    }

    fn zeros(&self, shape: &[usize]) -> Buf {
        wrap(shape, self.new_out(shape))
    }

    fn binary(&self, op: BinOp, a: &Buf, b: &Buf) -> Buf {
        assert_eq!(a.shape, b.shape, "binary op: shape mismatch");
        let n = a.len();
        let mut out = self.new_out(&a.shape);
        {
            let (x, y) = (get(a), get(b));
            let (ni, opi) = (n as i32, op as i32);
            let mut l = self.stream.launch_builder(self.f("binary"));
            l.arg(&mut out);
            l.arg(&*x);
            l.arg(&*y);
            l.arg(&ni);
            l.arg(&opi);
            unsafe {
                l.launch(cfg(n)).expect("CUDA launch failed");
            }
        }
        wrap(&a.shape, out)
    }

    fn unary(&self, op: UnOp, a: &Buf, k: f32) -> Buf {
        let n = a.len();
        let mut out = self.new_out(&a.shape);
        {
            let x = get(a);
            let (ni, opi) = (n as i32, op as i32);
            let mut l = self.stream.launch_builder(self.f("unary"));
            l.arg(&mut out);
            l.arg(&*x);
            l.arg(&ni);
            l.arg(&opi);
            l.arg(&k);
            unsafe {
                l.launch(cfg(n)).expect("CUDA launch failed");
            }
        }
        wrap(&a.shape, out)
    }

    fn matmul(&self, a: &Buf, b: &Buf, ta: bool, tb: bool) -> Buf {
        let (m, k, n) = mm_dims(&a.shape, &b.shape, ta, tb);
        let mut out = self.new_out(&[m, n]);
        {
            let (x, y) = (get(a), get(b));

            // cuBLAS is column-major. A row-major matrix read as column-major is
            // its transpose, so compute C^T = op(B)^T . op(A)^T by swapping the
            // operands; that result read back row-major is exactly C.
            let conf = GemmConfig::<f32> {
                transa: if tb {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                },
                transb: if ta {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                },
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha: 1.0,
                lda: (if tb { k } else { n }) as i32,
                ldb: (if ta { m } else { k }) as i32,
                beta: 0.0,
                ldc: n as i32,
            };
            let blas = self.blas.lock().expect("cuBLAS lock poisoned");
            unsafe {
                blas.gemm(conf, &*y, &*x, &mut out)
                    .expect("cuBLAS sgemm failed");
            }
        }
        wrap(&[m, n], out)
    }

    fn add_bias(&self, x: &Buf, bias: &Buf) -> Buf {
        let cols = x.shape[1];
        let n = x.len();
        let mut out = self.new_out(&x.shape);
        {
            let (xv, bv) = (get(x), get(bias));
            let (ni, ci) = (n as i32, cols as i32);
            let mut l = self.stream.launch_builder(self.f("add_bias"));
            l.arg(&mut out);
            l.arg(&*xv);
            l.arg(&*bv);
            l.arg(&ni);
            l.arg(&ci);
            unsafe {
                l.launch(cfg(n)).expect("CUDA launch failed");
            }
        }
        wrap(&x.shape, out)
    }

    fn sum_rows(&self, g: &Buf) -> Buf {
        let (rows, cols) = (g.shape[0], g.shape[1]);
        let mut out = self.new_out(&[cols]);
        {
            let gv = get(g);
            let (ri, ci) = (rows as i32, cols as i32);
            let mut l = self.stream.launch_builder(self.f("sum_rows"));
            l.arg(&mut out);
            l.arg(&*gv);
            l.arg(&ri);
            l.arg(&ci);
            unsafe {
                l.launch(cfg(cols)).expect("CUDA launch failed");
            }
        }
        wrap(&[cols], out)
    }

    fn sum_all(&self, a: &Buf) -> Buf {
        let n = a.len();
        let mut out = self.new_out(&[1]);
        {
            let x = get(a);
            let ni = n as i32;
            let one_block = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = self.stream.launch_builder(self.f("sum_all"));
            l.arg(&mut out);
            l.arg(&*x);
            l.arg(&ni);
            unsafe {
                l.launch(one_block).expect("CUDA launch failed");
            }
        }
        wrap(&[1], out)
    }

    fn broadcast(&self, s: &Buf, shape: &[usize]) -> Buf {
        let n: usize = shape.iter().product();
        let mut out = self.new_out(shape);
        {
            let sv = get(s);
            let ni = n as i32;
            let mut l = self.stream.launch_builder(self.f("broadcast"));
            l.arg(&mut out);
            l.arg(&*sv);
            l.arg(&ni);
            unsafe {
                l.launch(cfg(n)).expect("CUDA launch failed");
            }
        }
        wrap(shape, out)
    }

    fn xent_forward(&self, logits: &Buf, labels: &Buf) -> (Buf, Buf) {
        assert_eq!(
            logits.shape.len(),
            2,
            "cross_entropy: logits must be 2-D [batch, classes]"
        );
        let (rows, cols) = (logits.shape[0], logits.shape[1]);
        assert_eq!(
            labels.len(),
            rows,
            "cross_entropy: one label per row expected"
        );
        let mut probs = self.new_out(&[rows, cols]);
        let mut loss_rows = self.new_out(&[rows]);
        {
            let (lg, lb) = (get(logits), get(labels));
            let (ri, ci) = (rows as i32, cols as i32);
            let mut l = self.stream.launch_builder(self.f("xent_rows"));
            l.arg(&mut probs);
            l.arg(&mut loss_rows);
            l.arg(&*lg);
            l.arg(&*lb);
            l.arg(&ri);
            l.arg(&ci);
            unsafe {
                l.launch(cfg(rows)).expect("CUDA launch failed");
            }
        }
        let total = self.sum_all(&wrap(&[rows], loss_rows));
        let loss = self.unary(UnOp::Scale, &total, 1.0 / rows as f32);
        (loss, wrap(&[rows, cols], probs))
    }

    fn xent_backward(&self, probs: &Buf, labels: &Buf, g: &Buf) -> Buf {
        let (rows, cols) = (probs.shape[0], probs.shape[1]);
        let n = rows * cols;
        let mut out = self.new_out(&[rows, cols]);
        {
            let (pv, lv, gv) = (get(probs), get(labels), get(g));
            let (ni, ri, ci) = (n as i32, rows as i32, cols as i32);
            let mut l = self.stream.launch_builder(self.f("xent_grad"));
            l.arg(&mut out);
            l.arg(&*pv);
            l.arg(&*lv);
            l.arg(&*gv);
            l.arg(&ni);
            l.arg(&ri);
            l.arg(&ci);
            unsafe {
                l.launch(cfg(n)).expect("CUDA launch failed");
            }
        }
        wrap(&[rows, cols], out)
    }

    fn sgd_step(&self, w: &Buf, g: &Buf, vel: &Buf, lr: f32, momentum: f32) {
        let n = w.len();
        let mut wv = cell(w).borrow_mut();
        let gv = get(g);
        let mut vv = cell(vel).borrow_mut();
        let ni = n as i32;
        let mut l = self.stream.launch_builder(self.f("sgd"));
        l.arg(&mut *wv);
        l.arg(&*gv);
        l.arg(&mut *vv);
        l.arg(&ni);
        l.arg(&lr);
        l.arg(&momentum);
        unsafe {
            l.launch(cfg(n)).expect("CUDA launch failed");
        }
    }

    fn adam_step(&self, w: &Buf, g: &Buf, m: &Buf, v: &Buf, p: AdamParams) {
        let n = w.len();
        let step = p.lr / p.bc1;
        let isbc2 = 1.0 / p.bc2.sqrt();
        let lrwd = p.lr * p.weight_decay;
        let mut wv = cell(w).borrow_mut();
        let gv = get(g);
        let mut mv = cell(m).borrow_mut();
        let mut vv = cell(v).borrow_mut();
        let ni = n as i32;
        let mut l = self.stream.launch_builder(self.f("adam"));
        l.arg(&mut *wv);
        l.arg(&*gv);
        l.arg(&mut *mv);
        l.arg(&mut *vv);
        l.arg(&ni);
        l.arg(&step);
        l.arg(&p.beta1);
        l.arg(&p.beta2);
        l.arg(&p.eps);
        l.arg(&lrwd);
        l.arg(&isbc2);
        unsafe {
            l.launch(cfg(n)).expect("CUDA launch failed");
        }
    }
}
