// src/nn/activation.rs
// Activations have no parameters; they just wrap the Tensor ops.

use super::Module;
use crate::Tensor;

pub struct ReLU;
pub struct Sigmoid;
pub struct Tanh;

impl Module for ReLU {
    fn forward(&self, x: &Tensor) -> Tensor {
        x.relu()
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

impl Module for Sigmoid {
    fn forward(&self, x: &Tensor) -> Tensor {
        x.sigmoid()
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}

impl Module for Tanh {
    fn forward(&self, x: &Tensor) -> Tensor {
        x.tanh()
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
}
