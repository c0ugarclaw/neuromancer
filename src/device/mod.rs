// src/device/mod.rs
//
// Every tensor lives in a `Buf`, a buffer owned by one compute engine:
//   1. CUDA   (cuBLAS + NVRTC kernels)   NVIDIA only, needs `--features cuda`
//   2. wgpu   (WGSL compute shaders)     NVIDIA, AMD/Radeon, Intel via Vulkan/DX12/Metal
//   3. CPU    (ndarray)
// The engine is chosen once, on first use, in that order of preference.
// Data stays on the device between operations; it only crosses to the host
// when you call `.data()`, `.grad()` or `.item()` on a tensor.
//
// Environment variable NEUROMANCER_DEVICE:
//   cpu   force the CPU
//   wgpu  skip CUDA and use the wgpu backend

use ndarray::{ArrayD, IxDyn};
use std::any::Any;
use std::rc::Rc;
use std::sync::OnceLock;

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "gpu")]
mod gpu;

// ------------------------------------------------------------ op descriptions

/// Element-wise binary ops. For the *Grad ops the first operand is the
/// incoming gradient and the second is the saved forward value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    ReluGrad = 3,    // g * (x > 0)
    SigmoidGrad = 4, // g * y * (1 - y)
    TanhGrad = 5,    // g * (1 - y^2)
}

/// Element-wise unary ops (`k` is only used by Scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnOp {
    Scale = 0,
    Relu = 1,
    Sigmoid = 2,
    Tanh = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct AdamParams {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// 1 - beta1^t and 1 - beta2^t (bias corrections)
    pub bc1: f32,
    pub bc2: f32,
}

// ------------------------------------------------------------------- buffers

/// A tensor's storage, owned by whichever engine created it.
#[derive(Clone)]
pub struct Buf {
    pub shape: Vec<usize>,
    pub(crate) inner: Rc<dyn Any>,
}

impl Buf {
    pub(crate) fn new<T: Any>(shape: Vec<usize>, inner: T) -> Buf {
        Buf {
            shape,
            inner: Rc::new(inner),
        }
    }
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
    pub(crate) fn downcast<T: 'static>(&self) -> &T {
        self.inner
            .downcast_ref::<T>()
            .expect("buffer belongs to a different compute engine")
    }
}

/// Dimensions (m, k, n) of op(A) . op(B) where op transposes when asked.
pub(crate) fn mm_dims(a: &[usize], b: &[usize], ta: bool, tb: bool) -> (usize, usize, usize) {
    assert!(
        a.len() == 2 && b.len() == 2,
        "matmul: both operands must be 2-D"
    );
    let (m, k) = if ta { (a[1], a[0]) } else { (a[0], a[1]) };
    let (k2, n) = if tb { (b[1], b[0]) } else { (b[0], b[1]) };
    assert_eq!(k, k2, "matmul: inner dimensions differ ({k} vs {k2})");
    (m, k, n)
}

// -------------------------------------------------------------------- engine

/// Everything a backend must provide. All tensors are row-major f32.
pub trait Engine: Send + Sync {
    fn name(&self) -> String;

    fn upload(&self, a: &ArrayD<f32>) -> Buf;
    fn download(&self, b: &Buf) -> ArrayD<f32>;
    fn zeros(&self, shape: &[usize]) -> Buf;

    fn binary(&self, op: BinOp, a: &Buf, b: &Buf) -> Buf;
    fn unary(&self, op: UnOp, a: &Buf, k: f32) -> Buf;

    /// op(A) . op(B) for 2-D buffers; `ta` / `tb` transpose the operand.
    fn matmul(&self, a: &Buf, b: &Buf, ta: bool, tb: bool) -> Buf;

    /// x: [rows, cols] + bias: [cols]
    fn add_bias(&self, x: &Buf, bias: &Buf) -> Buf;
    /// [rows, cols] -> [cols]  (sum over rows; the bias gradient)
    fn sum_rows(&self, g: &Buf) -> Buf;
    /// any shape -> [1]
    fn sum_all(&self, a: &Buf) -> Buf;
    /// scalar [1] -> `shape`, every element equal to it
    fn broadcast(&self, s: &Buf, shape: &[usize]) -> Buf;

    /// Fused softmax cross-entropy. Returns (mean loss [1], softmax probs [rows, cols]).
    /// Labels are class indices stored as f32; out-of-range labels are clamped.
    fn xent_forward(&self, logits: &Buf, labels: &Buf) -> (Buf, Buf);
    /// (probs - one_hot(labels)) * g / rows
    fn xent_backward(&self, probs: &Buf, labels: &Buf, g: &Buf) -> Buf;

    /// In-place parameter updates.
    fn sgd_step(&self, w: &Buf, g: &Buf, vel: &Buf, lr: f32, momentum: f32);
    fn adam_step(&self, w: &Buf, g: &Buf, m: &Buf, v: &Buf, p: AdamParams);
}

// ----------------------------------------------------------------- selection

static ENGINE: OnceLock<Box<dyn Engine>> = OnceLock::new();

fn detect() -> Box<dyn Engine> {
    let pref = std::env::var("NEUROMANCER_DEVICE")
        .unwrap_or_default()
        .to_lowercase();

    if pref == "cpu" {
        return Box::new(cpu::Cpu);
    }

    #[cfg(feature = "cuda")]
    {
        if pref != "wgpu" {
            if let Some(e) = cuda::CudaEngine::new() {
                return Box::new(e);
            }
        }
    }

    #[cfg(feature = "gpu")]
    {
        if let Some(e) = gpu::WgpuEngine::new() {
            return Box::new(e);
        }
    }

    Box::new(cpu::Cpu)
}

/// The engine every tensor operation runs on.
pub fn engine() -> &'static dyn Engine {
    &**ENGINE.get_or_init(|| {
        let e = detect();
        println!("[neuromancer] compute device: {}", e.name());
        e
    })
}

/// Detect the device now (it also happens on first use) and return its name.
/// Call it at the top of `main` so the "compute device" line prints up front.
pub fn init() -> String {
    engine().name()
}

/// Run the backend self-test against the CPU reference (used by the tests).
pub fn verify() -> bool {
    self_test(engine())
}

// ----------------------------------------------------------------- self-test

fn pattern(shape: &[usize], seed: usize) -> ArrayD<f32> {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|i| ((i * 37 + seed * 11) % 23) as f32 * 0.1 - 1.1)
        .collect();
    ArrayD::from_shape_vec(IxDyn(shape), v).unwrap()
}

/// Runs every engine operation on small, awkwardly-sized inputs.
fn scenario(e: &dyn Engine) -> Vec<ArrayD<f32>> {
    let up = |shape: &[usize], seed: usize| e.upload(&pattern(shape, seed));
    let mut out = Vec::new();

    // matmul, including transposed operands and sizes that aren't tile multiples
    let a = up(&[17, 19], 1);
    let b = up(&[19, 13], 2);
    let bt = up(&[13, 19], 3);
    let at = up(&[19, 17], 4);
    out.push(e.download(&e.matmul(&a, &b, false, false)));
    out.push(e.download(&e.matmul(&a, &bt, false, true)));
    out.push(e.download(&e.matmul(&at, &b, true, false)));

    // element-wise
    let x = up(&[6, 5], 5);
    let y = up(&[6, 5], 6);
    for op in [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::ReluGrad,
        BinOp::SigmoidGrad,
        BinOp::TanhGrad,
    ] {
        out.push(e.download(&e.binary(op, &x, &y)));
    }
    for (op, k) in [
        (UnOp::Scale, 0.7f32),
        (UnOp::Relu, 0.0),
        (UnOp::Sigmoid, 0.0),
        (UnOp::Tanh, 0.0),
    ] {
        out.push(e.download(&e.unary(op, &x, k)));
    }

    // bias and reductions
    let bias = up(&[5], 7);
    out.push(e.download(&e.add_bias(&x, &bias)));
    out.push(e.download(&e.sum_rows(&x)));
    let s = e.sum_all(&x);
    out.push(e.download(&s));
    out.push(e.download(&e.broadcast(&s, &[6, 5])));

    // fused cross-entropy
    let labels = e.upload(
        &ArrayD::from_shape_vec(IxDyn(&[6, 1]), (0..6).map(|i| (i % 5) as f32).collect()).unwrap(),
    );
    let (loss, probs) = e.xent_forward(&x, &labels);
    out.push(e.download(&loss));
    out.push(e.download(&probs));
    let g = up(&[1], 8);
    out.push(e.download(&e.xent_backward(&probs, &labels, &g)));

    // optimizers
    let grad = up(&[6, 5], 9);
    let w = e.upload(&pattern(&[6, 5], 10));
    let vel = e.zeros(&[6, 5]);
    e.sgd_step(&w, &grad, &vel, 0.1, 0.9);
    e.sgd_step(&w, &grad, &vel, 0.1, 0.9);
    out.push(e.download(&w));

    let w = e.upload(&pattern(&[6, 5], 10));
    let m = e.zeros(&[6, 5]);
    let v = e.zeros(&[6, 5]);
    for t in 1..=2 {
        e.adam_step(
            &w,
            &grad,
            &m,
            &v,
            AdamParams {
                lr: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                bc1: 1.0 - 0.9f32.powi(t),
                bc2: 1.0 - 0.999f32.powi(t),
            },
        );
    }
    out.push(e.download(&w));
    out
}

/// Compare `e` against the CPU reference on every operation.
fn self_test(e: &dyn Engine) -> bool {
    let got = scenario(e);
    let want = scenario(&cpu::Cpu);
    got.len() == want.len()
        && got.iter().zip(&want).all(|(g, w)| {
            g.shape() == w.shape()
                && g.iter()
                    .zip(w.iter())
                    .all(|(a, b)| a.is_finite() && (a - b).abs() <= 1e-3 + 2e-3 * b.abs())
        })
}

/// Self-test that turns a panic inside a backend into a plain `false`, so a
/// broken driver makes Neuromancer fall back instead of crashing at startup.
#[allow(dead_code)]
pub(crate) fn passes_self_test(e: &dyn Engine) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self_test(e))).unwrap_or(false)
}
