// src/nn/mod.rs

pub mod activation;
pub mod linear;
pub mod loss;

// Re-exports so callers can write `nn::Linear` instead of `nn::linear::Linear`
pub use activation::{ReLU, Sigmoid, Tanh};
pub use linear::Linear;

use crate::Tensor;

/// Anything with a forward pass and (possibly) learnable parameters.
pub trait Module {
    fn forward(&self, x: &Tensor) -> Tensor;

    /// Handles to the learnable tensors, for the optimizer.
    /// Tensors are Rc handles, so the optimizer updates the model's own weights.
    fn parameters(&self) -> Vec<Tensor>;
}

/// Runs layers one after another.
pub struct Sequential {
    pub layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn Module>>) -> Self {
        Sequential { layers }
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.layers
            .iter()
            .fold(x.clone(), |acc, layer| layer.forward(&acc))
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }
}
