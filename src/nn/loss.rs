// src/nn/loss.rs

use crate::device::engine;
use crate::Tensor;
use ndarray::Ix2;

/// Mean squared error: mean((pred - target)^2).
/// Built entirely from existing ops, so autograd comes for free.
pub fn mse(pred: &Tensor, target: &Tensor) -> Tensor {
    let n = pred.shape().iter().product::<usize>() as f32;
    let diff = pred.sub(target);
    diff.mul(&diff).sum().scale(1.0 / n)
}

/// Softmax cross-entropy, fused into one op for numerical stability. Runs on
/// the compute device, so the logits never travel back to the host.
///
/// logits:  [batch, classes]  raw scores (no softmax applied)
/// targets: [batch, 1]        class indices stored as f32 (what Dataset::set_target gives you)
///
/// Backward is the clean closed form: (softmax(x) - one_hot(target)) / batch.
/// Labels outside 0..classes are clamped rather than rejected.
pub fn cross_entropy(logits: &Tensor, targets: &Tensor) -> Tensor {
    let e = engine();
    let shape = logits.shape();
    assert_eq!(
        shape.len(),
        2,
        "cross_entropy: logits must be 2-D [batch, classes]"
    );
    assert_eq!(
        targets.shape().iter().product::<usize>(),
        shape[0],
        "cross_entropy: one label per row expected"
    );

    let labels = targets.buf();
    let (loss, probs) = e.xent_forward(&logits.buf(), &labels);
    Tensor::from_op(
        loss,
        vec![logits.clone()],
        Box::new(move |g| vec![e.xent_backward(&probs, &labels, g)]),
    )
}

/// Fraction of rows where argmax(logits) equals the target class.
/// Copies the logits to the host, so use it for evaluation, not every step.
pub fn accuracy(logits: &Tensor, targets: &Tensor) -> f32 {
    let x = logits
        .data()
        .into_dimensionality::<Ix2>()
        .expect("accuracy: logits must be 2-D");
    let t = targets.data();
    let mut correct = 0usize;
    for (i, &label) in t.iter().enumerate() {
        let pred = x
            .row(i)
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(idx, _)| idx)
            .unwrap();
        if pred == label.round() as usize {
            correct += 1;
        }
    }
    correct as f32 / t.len() as f32
}
