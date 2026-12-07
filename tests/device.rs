// tests/device.rs
// Run:  cargo test --test device -- --nocapture
//
// These run on whichever engine was detected (CUDA, then wgpu, then CPU), so
// on a GPU machine they exercise the real kernels. With NEUROMANCER_DEVICE=cpu
// they test the CPU engine instead.

use ndarray::{arr1, Array2};
use neuromancer::device;
use neuromancer::optim::{Adam, Sgd};
use neuromancer::rng::Rng;
use neuromancer::Tensor;

fn random(rows: usize, cols: usize, rng: &mut Rng) -> Array2<f32> {
    Array2::from_shape_fn((rows, cols), |_| rng.uniform() * 2.0 - 1.0)
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < tol, "{what}: max abs difference {worst}");
}

fn flat(a: &ndarray::ArrayD<f32>) -> Vec<f32> {
    a.iter().copied().collect()
}

#[test]
fn engine_passes_self_test() {
    println!("device: {}", device::init());
    // Every engine operation, compared with the CPU reference.
    assert!(
        device::verify(),
        "the active engine disagrees with the CPU reference"
    );
}

#[test]
fn matmul_matches_ndarray() {
    // Sizes are not multiples of the 32x32 GPU tile.
    let mut rng = Rng::new(1);
    for &(m, k, n) in &[(130, 257, 67), (300, 31, 211), (65, 513, 33)] {
        let a = random(m, k, &mut rng);
        let b = random(k, n, &mut rng);
        let got = Tensor::from_array2(a.clone(), false)
            .matmul(&Tensor::from_array2(b.clone(), false))
            .data();
        let want = a.dot(&b);
        close(
            &flat(&got),
            &want.iter().copied().collect::<Vec<_>>(),
            1e-3,
            &format!("{m}x{k}.{k}x{n}"),
        );
    }
}

#[test]
fn matmul_backward_matches_ndarray() {
    // loss = sum(A . B)  =>  dA = ones . B^T,  dB = A^T . ones
    let mut rng = Rng::new(2);
    let (m, k, n) = (130, 257, 67);
    let a = random(m, k, &mut rng);
    let b = random(k, n, &mut rng);
    let ta = Tensor::from_array2(a.clone(), true);
    let tb = Tensor::from_array2(b.clone(), true);
    ta.matmul(&tb).sum().backward();

    let ones = Array2::<f32>::ones((m, n));
    close(
        &flat(&ta.grad().unwrap()),
        &ones.dot(&b.t()).iter().copied().collect::<Vec<_>>(),
        1e-2,
        "dA",
    );
    close(
        &flat(&tb.grad().unwrap()),
        &a.t().dot(&ones).iter().copied().collect::<Vec<_>>(),
        1e-2,
        "dB",
    );
}

#[test]
fn sgd_step_matches_formula() {
    // loss = sum(w*w) -> grad = 2w ; w -= lr * grad
    let w = Tensor::new(arr1(&[1.0, 2.0, 3.0]).into_dyn(), true);
    let mut opt = Sgd::new(vec![w.clone()], 0.1);
    opt.zero_grad();
    w.mul(&w).sum().backward();
    opt.step();
    close(&flat(&w.data()), &[0.8, 1.6, 2.4], 1e-5, "sgd");
}

#[test]
fn adam_first_step_moves_by_lr() {
    // On step 1, m_hat / (sqrt(v_hat) + eps) is about sign(g), so each weight moves by about lr.
    let w = Tensor::new(arr1(&[1.0, 2.0, 3.0]).into_dyn(), true);
    let mut opt = Adam::new(vec![w.clone()], 0.1);
    opt.zero_grad();
    w.mul(&w).sum().backward();
    opt.step();
    close(&flat(&w.data()), &[0.9, 1.9, 2.9], 1e-3, "adam");
}

#[test]
fn parameters_stay_on_device_across_steps() {
    // Several full steps with no host copies in between must still learn:
    // minimize sum((w - 3)^2) starting from 0.
    let w = Tensor::new(arr1(&[0.0, 0.0]).into_dyn(), true);
    let target = Tensor::new(arr1(&[3.0, 3.0]).into_dyn(), false);
    let mut opt = Adam::new(vec![w.clone()], 0.2);
    for _ in 0..200 {
        opt.zero_grad();
        let d = w.sub(&target);
        d.mul(&d).sum().backward();
        opt.step();
    }
    close(&flat(&w.data()), &[3.0, 3.0], 5e-2, "converged weights");
}
