// src/nn/linear.rs

use super::Module;
use crate::Tensor;
use crate::rng::Rng;
use ndarray::{Array1, Array2};

/// y = x . W + b      x: [batch, n_in]   W: [n_in, n_out]   b: [n_out]
pub struct Linear {
    pub w: Tensor,
    pub b: Tensor,
}

impl Linear {
    /// Kaiming/He initialization (std = sqrt(2 / n_in)), suited to ReLU networks.
    pub fn new(n_in: usize, n_out: usize, rng: &mut Rng) -> Self {
        let std = (2.0 / n_in as f32).sqrt();
        let w = Array2::from_shape_fn((n_in, n_out), |_| rng.normal() * std);
        let b = Array1::<f32>::zeros(n_out);
        Linear {
            w: Tensor::new(w.into_dyn(), true),
            b: Tensor::new(b.into_dyn(), true),
        }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.w).add_bias(&self.b)
    }

    fn parameters(&self) -> Vec<Tensor> {
        vec![self.w.clone(), self.b.clone()]
    }
}
