// src/device/gpu.rs
//
// wgpu engine: WGSL compute shaders for every operation, running on Vulkan
// (NVIDIA, AMD, Intel on Linux/Windows), DirectX 12 (Windows) or Metal
// (macOS). Tensors stay in GPU buffers between operations. One code path
// covers NVIDIA and Radeon cards; no CUDA or ROCm install is needed.
//
// Pinned to wgpu 22.x: the wgpu API changes between major versions.

use super::{mm_dims, AdamParams, BinOp, Buf, Engine, UnOp};
use ndarray::{ArrayD, IxDyn};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

struct WBuf(wgpu::Buffer);

pub struct WgpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
    max_bytes: u64,
    label: String,
}

// Shared by every kernel. Parameters arrive in one uniform: 8 u32 values,
// floats are passed as raw bits and recovered with bitcast<f32>().
const PRE: &str = r#"
struct P { a: vec4<u32>, b: vec4<u32> };
@group(0) @binding(0) var<uniform> p: P;

// Linear thread index for a 1-D launch spread over a 2-D grid of 256-thread groups.
fn idx(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.y * (nwg.x * 256u) + gid.x;
}
"#;

const BINARY: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    let x = a[i];
    let y = b[i];
    var r = 0.0;
    switch (p.a.y) {
        case 0u: { r = x + y; }
        case 1u: { r = x - y; }
        case 2u: { r = x * y; }
        case 3u: { if (y > 0.0) { r = x; } }
        case 4u: { r = x * y * (1.0 - y); }
        default: { r = x * (1.0 - y * y); }
    }
    out[i] = r;
}
"#;

const UNARY: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    let x = a[i];
    var r = 0.0;
    switch (p.a.y) {
        case 0u: { r = x * bitcast<f32>(p.b.x); }
        case 1u: { r = max(x, 0.0); }
        case 2u: { r = 1.0 / (1.0 + exp(-x)); }
        default: { r = tanh(clamp(x, -20.0, 20.0)); }
    }
    out[i] = r;
}
"#;

const ADD_BIAS: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    out[i] = x[i] + bias[i % p.a.y];
}
"#;

const SUM_ROWS: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cols = p.a.x;
    let rows = p.a.y;
    let c = gid.x;
    if (c >= cols) { return; }
    var s = 0.0;
    for (var r = 0u; r < rows; r = r + 1u) {
        s = s + g[r * cols + c];
    }
    out[c] = s;
}
"#;

const SUM_ALL: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<f32>;
var<workgroup> s: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
    var acc = 0.0;
    for (var i = t; i < p.a.x; i = i + 256u) {
        acc = acc + a[i];
    }
    s[t] = acc;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (t < st) { s[t] = s[t] + s[t + st]; }
        workgroupBarrier();
    }
    if (t == 0u) { out[0] = s[0]; }
}
"#;

const BROADCAST: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> s: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    out[i] = s[0];
}
"#;

const XENT_ROWS: &str = r#"
@group(0) @binding(1) var<storage, read_write> probs: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss_rows: array<f32>;
@group(0) @binding(3) var<storage, read> logits: array<f32>;
@group(0) @binding(4) var<storage, read> labels: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rows = p.a.x;
    let cols = p.a.y;
    let r = gid.x;
    if (r >= rows) { return; }
    let base = r * cols;
    var mx = logits[base];
    for (var j = 1u; j < cols; j = j + 1u) {
        mx = max(mx, logits[base + j]);
    }
    var sum = 0.0;
    for (var j = 0u; j < cols; j = j + 1u) {
        let e = exp(logits[base + j] - mx);
        probs[base + j] = e;
        sum = sum + e;
    }
    for (var j = 0u; j < cols; j = j + 1u) {
        probs[base + j] = probs[base + j] / sum;
    }
    var lab = i32(labels[r] + 0.5);
    lab = clamp(lab, 0, i32(cols) - 1);
    loss_rows[r] = -log(max(probs[base + u32(lab)], 1e-12));
}
"#;

const XENT_GRAD: &str = r#"
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> probs: array<f32>;
@group(0) @binding(3) var<storage, read> labels: array<f32>;
@group(0) @binding(4) var<storage, read> g: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    let cols = p.a.y;
    let rows = p.a.z;
    let r = i / cols;
    let j = i % cols;
    var lab = i32(labels[r] + 0.5);
    lab = clamp(lab, 0, i32(cols) - 1);
    var t = 0.0;
    if (j == u32(lab)) { t = 1.0; }
    out[i] = (probs[i] - t) * g[0] / f32(rows);
}
"#;

const SGD: &str = r#"
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    let lr = bitcast<f32>(p.b.x);
    let mu = bitcast<f32>(p.b.y);
    if (mu > 0.0) {
        v[i] = mu * v[i] + g[i];
        w[i] = w[i] - lr * v[i];
    } else {
        w[i] = w[i] - lr * g[i];
    }
}
"#;

// step = lr / bc1,  isbc2 = 1 / sqrt(bc2),  lrwd = lr * weight_decay
const ADAM: &str = r#"
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = idx(gid, nwg);
    if (i >= p.a.x) { return; }
    let step = bitcast<f32>(p.b.x);
    let b1 = bitcast<f32>(p.b.y);
    let b2 = bitcast<f32>(p.b.z);
    let eps = bitcast<f32>(p.b.w);
    let lrwd = bitcast<f32>(p.a.y);
    let isbc2 = bitcast<f32>(p.a.z);
    let gi = g[i];
    let mi = b1 * m[i] + (1.0 - b1) * gi;
    let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    var wi = w[i];
    wi = wi - lrwd * wi;
    wi = wi - step * mi / (sqrt(vi) * isbc2 + eps);
    w[i] = wi;
}
"#;

// Strided so transposed operands need no copy:  A[i,k] = a[i*asr + k*asc],
// B[k,j] = b[k*bsr + j*bsc].  Each 8x8 workgroup computes a 32x32 block of C;
// every thread keeps a 4x4 block of accumulators in registers.
// p.a = (m, k, n, _)   p.b = (asr, asc, bsr, bsc)
const MATMUL: &str = r#"
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

const BM: u32 = 32u;
const BN: u32 = 32u;
const BK: u32 = 16u;

var<workgroup> ta: array<f32, 512>; // BM x BK, index = row * BK + k
var<workgroup> tb: array<f32, 512>; // BK x BN, index = k * BN + col

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let m = p.a.x;
    let kk_total = p.a.y;
    let n = p.a.z;
    let asr = p.b.x;
    let asc = p.b.y;
    let bsr = p.b.z;
    let bsc = p.b.w;

    let row0 = wid.y * BM;
    let col0 = wid.x * BN;

    var acc: array<f32, 16>;
    let tiles = (kk_total + BK - 1u) / BK;

    for (var t = 0u; t < tiles; t = t + 1u) {
        for (var s = 0u; s < 8u; s = s + 1u) {
            let id = li + s * 64u;

            let ar = id / BK;
            let ak = id % BK;
            let grow = row0 + ar;
            let gk = t * BK + ak;
            if (grow < m && gk < kk_total) {
                ta[id] = a[grow * asr + gk * asc];
            } else {
                ta[id] = 0.0;
            }

            let bk = id / BN;
            let bc = id % BN;
            let gk2 = t * BK + bk;
            let gcol = col0 + bc;
            if (gk2 < kk_total && gcol < n) {
                tb[id] = b[gk2 * bsr + gcol * bsc];
            } else {
                tb[id] = 0.0;
            }
        }
        workgroupBarrier();

        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            var ra: array<f32, 4>;
            var rb: array<f32, 4>;
            for (var i = 0u; i < 4u; i = i + 1u) {
                ra[i] = ta[(lid.y * 4u + i) * BK + kk];
                rb[i] = tb[kk * BN + lid.x * 4u + i];
            }
            for (var i = 0u; i < 4u; i = i + 1u) {
                for (var j = 0u; j < 4u; j = j + 1u) {
                    acc[i * 4u + j] = acc[i * 4u + j] + ra[i] * rb[j];
                }
            }
        }
        workgroupBarrier();
    }

    for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            let r = row0 + lid.y * 4u + i;
            let c = col0 + lid.x * 4u + j;
            if (r < m && c < n) {
                out[r * n + c] = acc[i * 4u + j];
            }
        }
    }
}
"#;

const KERNELS: &[(&str, &str)] = &[
    ("binary", BINARY),
    ("unary", UNARY),
    ("add_bias", ADD_BIAS),
    ("sum_rows", SUM_ROWS),
    ("sum_all", SUM_ALL),
    ("broadcast", BROADCAST),
    ("xent_rows", XENT_ROWS),
    ("xent_grad", XENT_GRAD),
    ("sgd", SGD),
    ("adam", ADAM),
    ("matmul", MATMUL),
];

fn vendor_name(id: u32) -> &'static str {
    match id {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        _ => "Unknown",
    }
}

/// Lower is better: discrete NVIDIA/AMD, other discrete, integrated, virtual.
fn score(info: &wgpu::AdapterInfo) -> u8 {
    match info.device_type {
        wgpu::DeviceType::DiscreteGpu => {
            if matches!(info.vendor, 0x10DE | 0x1002) {
                0
            } else {
                1
            }
        }
        wgpu::DeviceType::IntegratedGpu => 2,
        _ => 3,
    }
}

fn wb(b: &Buf) -> &wgpu::Buffer {
    &b.downcast::<WBuf>().0
}

fn bits(x: f32) -> u32 {
    x.to_bits()
}

/// (x, y, z) workgroup counts for a 1-D launch of `n` threads, `wg` per group.
fn groups_1d(n: usize, wg: usize) -> (u32, u32, u32) {
    let g = n.div_ceil(wg).max(1);
    (g.min(65535) as u32, g.div_ceil(65535) as u32, 1)
}

impl WgpuEngine {
    /// Best real GPU, or None (the caller then falls back to the CPU).
    /// Software renderers (llvmpipe, WARP) are ignored.
    pub fn new() -> Option<WgpuEngine> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY, // Vulkan | DX12 | Metal
            ..Default::default()
        });

        let mut candidates: Vec<wgpu::Adapter> = instance
            .enumerate_adapters(wgpu::Backends::PRIMARY)
            .into_iter()
            .filter(|a| {
                matches!(
                    a.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu
                        | wgpu::DeviceType::IntegratedGpu
                        | wgpu::DeviceType::VirtualGpu
                )
            })
            .collect();
        candidates.sort_by_key(|a| score(&a.get_info()));

        candidates.into_iter().find_map(Self::from_adapter)
    }

    fn from_adapter(adapter: wgpu::Adapter) -> Option<WgpuEngine> {
        let info = adapter.get_info();
        let limits = adapter.limits();

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("neuromancer"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        // Build every pipeline; any shader error disables this backend
        // instead of panicking.
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut pipelines = HashMap::new();
        for &(name, body) in KERNELS {
            let src = format!("{PRE}{body}");
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: "main",
                compilation_options: Default::default(),
                cache: None,
            });
            pipelines.insert(name, pipeline);
        }
        if pollster::block_on(device.pop_error_scope()).is_some() {
            return None;
        }

        let engine = WgpuEngine {
            device,
            queue,
            pipelines,
            max_bytes: (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size),
            label: format!(
                "GPU ({}) {} via {:?} (wgpu compute shaders)",
                vendor_name(info.vendor),
                info.name,
                info.backend
            ),
        };
        super::passes_self_test(&engine).then_some(engine)
    }

    fn alloc(&self, shape: &[usize]) -> Buf {
        let n: usize = shape.iter().product();
        let bytes = ((n * 4) as u64).max(4);
        assert!(
            bytes <= self.max_bytes,
            "tensor of {n} elements exceeds this GPU's buffer limit; use a smaller batch"
        );
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Buf::new(shape.to_vec(), WBuf(buffer))
    }

    /// Record and submit one compute dispatch. Binding 0 is the parameter
    /// uniform; the storage buffers follow as bindings 1, 2, 3, ...
    fn run(&self, kernel: &str, bufs: &[&wgpu::Buffer], params: [u32; 8], groups: (u32, u32, u32)) {
        let pipeline = self
            .pipelines
            .get(kernel)
            .unwrap_or_else(|| panic!("missing GPU kernel '{kernel}'"));
        let uniform = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: b.as_entire_binding(),
            });
        }
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(kernel),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, groups.2);
        }
        self.queue.submit(Some(enc.finish()));
    }
}

impl Engine for WgpuEngine {
    fn name(&self) -> String {
        self.label.clone()
    }

    fn upload(&self, a: &ArrayD<f32>) -> Buf {
        let v: Vec<f32> = a.iter().copied().collect();
        let bytes = ((v.len() * 4) as u64).max(4);
        assert!(
            bytes <= self.max_bytes,
            "tensor exceeds this GPU's buffer limit"
        );
        let mut contents = bytemuck::cast_slice::<f32, u8>(&v).to_vec();
        contents.resize(bytes as usize, 0);
        let buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &contents,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        Buf::new(a.shape().to_vec(), WBuf(buffer))
    }

    fn download(&self, b: &Buf) -> ArrayD<f32> {
        let n = b.len();
        let size = ((n * 4) as u64).max(4);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(wb(b), 0, &staging, 0, size);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .expect("GPU readback channel closed")
            .expect("GPU readback failed");

        let data = slice.get_mapped_range();
        let v: Vec<f32> = bytemuck::cast_slice(&data[..n * 4]).to_vec();
        drop(data);
        staging.unmap();
        ArrayD::from_shape_vec(IxDyn(&b.shape), v).unwrap()
    }

    fn zeros(&self, shape: &[usize]) -> Buf {
        self.alloc(shape) // wgpu zero-initializes new buffers
    }

    fn binary(&self, op: BinOp, a: &Buf, b: &Buf) -> Buf {
        assert_eq!(a.shape, b.shape, "binary op: shape mismatch");
        let n = a.len();
        let out = self.alloc(&a.shape);
        self.run(
            "binary",
            &[wb(&out), wb(a), wb(b)],
            [n as u32, op as u32, 0, 0, 0, 0, 0, 0],
            groups_1d(n, 256),
        );
        out
    }

    fn unary(&self, op: UnOp, a: &Buf, k: f32) -> Buf {
        let n = a.len();
        let out = self.alloc(&a.shape);
        self.run(
            "unary",
            &[wb(&out), wb(a)],
            [n as u32, op as u32, 0, 0, bits(k), 0, 0, 0],
            groups_1d(n, 256),
        );
        out
    }

    fn matmul(&self, a: &Buf, b: &Buf, ta: bool, tb: bool) -> Buf {
        let (m, k, n) = mm_dims(&a.shape, &b.shape, ta, tb);
        let out = self.alloc(&[m, n]);
        // Strides into the stored (row-major) buffers; swapping them transposes.
        let (asr, asc) = if ta { (1, m) } else { (k, 1) };
        let (bsr, bsc) = if tb { (1, k) } else { (n, 1) };
        let (gx, gy) = (n.div_ceil(32), m.div_ceil(32));
        assert!(
            gx <= 65535 && gy <= 65535,
            "matmul too large for one GPU dispatch"
        );
        self.run(
            "matmul",
            &[wb(a), wb(b), wb(&out)],
            [
                m as u32, k as u32, n as u32, 0, asr as u32, asc as u32, bsr as u32, bsc as u32,
            ],
            (gx as u32, gy as u32, 1),
        );
        out
    }

    fn add_bias(&self, x: &Buf, bias: &Buf) -> Buf {
        let cols = x.shape[1];
        let n = x.len();
        let out = self.alloc(&x.shape);
        self.run(
            "add_bias",
            &[wb(&out), wb(x), wb(bias)],
            [n as u32, cols as u32, 0, 0, 0, 0, 0, 0],
            groups_1d(n, 256),
        );
        out
    }

    fn sum_rows(&self, g: &Buf) -> Buf {
        let (rows, cols) = (g.shape[0], g.shape[1]);
        let out = self.alloc(&[cols]);
        self.run(
            "sum_rows",
            &[wb(&out), wb(g)],
            [cols as u32, rows as u32, 0, 0, 0, 0, 0, 0],
            groups_1d(cols, 64),
        );
        out
    }

    fn sum_all(&self, a: &Buf) -> Buf {
        let out = self.alloc(&[1]);
        self.run(
            "sum_all",
            &[wb(&out), wb(a)],
            [a.len() as u32, 0, 0, 0, 0, 0, 0, 0],
            (1, 1, 1),
        );
        out
    }

    fn broadcast(&self, s: &Buf, shape: &[usize]) -> Buf {
        let n: usize = shape.iter().product();
        let out = self.alloc(shape);
        self.run(
            "broadcast",
            &[wb(&out), wb(s)],
            [n as u32, 0, 0, 0, 0, 0, 0, 0],
            groups_1d(n, 256),
        );
        out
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
        let probs = self.alloc(&[rows, cols]);
        let loss_rows = self.alloc(&[rows]);
        self.run(
            "xent_rows",
            &[wb(&probs), wb(&loss_rows), wb(logits), wb(labels)],
            [rows as u32, cols as u32, 0, 0, 0, 0, 0, 0],
            groups_1d(rows, 64),
        );
        let total = self.sum_all(&loss_rows);
        let loss = self.unary(UnOp::Scale, &total, 1.0 / rows as f32);
        (loss, probs)
    }

    fn xent_backward(&self, probs: &Buf, labels: &Buf, g: &Buf) -> Buf {
        let (rows, cols) = (probs.shape[0], probs.shape[1]);
        let n = rows * cols;
        let out = self.alloc(&[rows, cols]);
        self.run(
            "xent_grad",
            &[wb(&out), wb(probs), wb(labels), wb(g)],
            [n as u32, cols as u32, rows as u32, 0, 0, 0, 0, 0],
            groups_1d(n, 256),
        );
        out
    }

    fn sgd_step(&self, w: &Buf, g: &Buf, vel: &Buf, lr: f32, momentum: f32) {
        let n = w.len();
        self.run(
            "sgd",
            &[wb(w), wb(g), wb(vel)],
            [n as u32, 0, 0, 0, bits(lr), bits(momentum), 0, 0],
            groups_1d(n, 256),
        );
    }

    fn adam_step(&self, w: &Buf, g: &Buf, m: &Buf, v: &Buf, p: AdamParams) {
        let n = w.len();
        let step = p.lr / p.bc1;
        let isbc2 = 1.0 / p.bc2.sqrt();
        let lrwd = p.lr * p.weight_decay;
        self.run(
            "adam",
            &[wb(w), wb(g), wb(m), wb(v)],
            [
                n as u32,
                bits(lrwd),
                bits(isbc2),
                0,
                bits(step),
                bits(p.beta1),
                bits(p.beta2),
                bits(p.eps),
            ],
            groups_1d(n, 256),
        );
    }
}
