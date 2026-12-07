
// tests/gradcheck.rs
// Compares autograd gradients against numerical ones: (f(x+e) - f(x-e)) / 2e.
// Run:  cargo test

use ndarray::{arr1, arr2, ArrayD};
use neuromancer::nn::loss::{cross_entropy, mse};
use neuromancer::Tensor;

/// `f` must return a scalar tensor (shape [1]).
fn grad_check(name: &str, f: impl Fn(&Tensor) -> Tensor, input: ArrayD<f32>) {
    let eps = 1e-2f32;

    let x = Tensor::new(input.clone(), true);
    f(&x).backward();
    let analytic = x.grad().expect("no gradient reached the input");

    for i in 0..input.len() {
        let mut hi = input.clone();
        let mut lo = input.clone();
        hi.as_slice_mut().unwrap()[i] += eps;
        lo.as_slice_mut().unwrap()[i] -= eps;

        let fh = f(&Tensor::new(hi, false)).item();
        let fl = f(&Tensor::new(lo, false)).item();
        let numeric = (fh - fl) / (2.0 * eps);
        let ana = analytic.iter().nth(i).copied().unwrap();

        assert!(
            (numeric - ana).abs() < 1e-2 + 1e-2 * ana.abs(),
            "{name}[{i}]: numeric {numeric} vs analytic {ana}"
        );
    }
}

#[test]
fn sigmoid() {
    grad_check("sigmoid", |x| x.sigmoid().sum(), arr1(&[-1.0, 0.5, 2.0]).into_dyn());
}

#[test]
fn tanh() {
    grad_check("tanh", |x| x.tanh().sum(), arr1(&[-1.0, 0.5, 2.0]).into_dyn());
}

#[test]
fn scale() {
    grad_check("scale", |x| x.scale(3.0).sum(), arr1(&[1.0, -2.0, 0.5]).into_dyn());
}

#[test]
fn sub_squared() {
    let c = Tensor::new(arr1(&[0.3, 0.3, 0.3]).into_dyn(), false);
    grad_check(
        "sub",
        move |x| {
            let d = x.sub(&c);
            d.mul(&d).sum()
        },
        arr1(&[1.0, -2.0, 0.5]).into_dyn(),
    );
}

#[test]
fn add_bias_wrt_bias() {
    let x = Tensor::new(arr2(&[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]).into_dyn(), false);
    grad_check(
        "add_bias(bias)",
        move |b| {
            let out = x.add_bias(b);
            out.mul(&out).sum()
        },
        arr1(&[0.1, -0.2, 0.3]).into_dyn(),
    );
}

#[test]
fn add_bias_wrt_input() {
    let b = Tensor::new(arr1(&[0.1, -0.2, 0.3]).into_dyn(), false);
    grad_check(
        "add_bias(x)",
        move |x| {
            let out = x.add_bias(&b);
            out.mul(&out).sum()
        },
        arr2(&[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]).into_dyn(),
    );
}

#[test]
fn matmul_wrt_left() {
    let b = Tensor::new(arr2(&[[0.5, -1.0], [2.0, 0.3], [-0.7, 1.1]]).into_dyn(), false);
    grad_check(
        "matmul(A)",
        move |a| {
            let out = a.matmul(&b);
            out.mul(&out).sum()
        },
        arr2(&[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]).into_dyn(),
    );
}

#[test]
fn matmul_wrt_right() {
    let a = Tensor::new(arr2(&[[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]).into_dyn(), false);
    grad_check(
        "matmul(B)",
        move |b| {
            let out = a.matmul(b);
            out.mul(&out).sum()
        },
        arr2(&[[0.5, -1.0], [2.0, 0.3], [-0.7, 1.1]]).into_dyn(),
    );
}

#[test]
fn mse_loss() {
    let target = Tensor::new(arr2(&[[1.0, 0.0], [0.0, 1.0]]).into_dyn(), false);
    grad_check(
        "mse",
        move |p| mse(p, &target),
        arr2(&[[0.2, 0.7], [0.4, 0.1]]).into_dyn(),
    );
}

#[test]
fn cross_entropy_loss() {
    let targets = Tensor::new(arr2(&[[1.0], [0.0], [3.0]]).into_dyn(), false);
    grad_check(
        "cross_entropy",
        move |logits| cross_entropy(logits, &targets),
        arr2(&[
            [0.2, 1.5, -0.3, 0.1],
            [2.0, 0.1, 0.4, -1.0],
            [0.3, 0.2, 0.1, 1.2],
        ])
        .into_dyn(),
    );
}

#[test]
fn two_layer_chain() {
    // relu(x . W1) . W2, checks gradients flowing through several ops at once.
    let w1 = Tensor::new(arr2(&[[0.5, -0.4], [0.3, 0.8]]).into_dyn(), false);
    let w2 = Tensor::new(arr2(&[[1.0], [-0.5]]).into_dyn(), false);
    grad_check(
        "chain",
        move |x| x.matmul(&w1).tanh().matmul(&w2).sum(),
        arr2(&[[0.6, -0.2], [1.1, 0.4]]).into_dyn(),
    );
}
