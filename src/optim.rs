// src/optim.rs
// Optimizers update parameters in place, on whichever device holds them.
// Gradients and optimizer state never leave the GPU.

use crate::device::{engine, AdamParams, Buf};
use crate::Tensor;

fn zeros_like(p: &Tensor) -> Buf {
    engine().zeros(&p.shape())
}

// ------------------------------------------------------------------- SGD

/// Stochastic gradient descent, optionally with momentum.
///   plain:     w -= lr * g
///   momentum:  v = mu * v + g;  w -= lr * v
pub struct Sgd {
    params: Vec<Tensor>,
    lr: f32,
    momentum: f32,
    velocity: Vec<Buf>,
}

impl Sgd {
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self {
        let velocity = params.iter().map(zeros_like).collect();
        Sgd {
            params,
            lr,
            momentum: 0.0,
            velocity,
        }
    }

    pub fn with_momentum(mut self, momentum: f32) -> Self {
        self.momentum = momentum;
        self
    }

    pub fn step(&mut self) {
        let e = engine();
        for (p, vel) in self.params.iter().zip(&self.velocity) {
            let inner = p.0.borrow();
            let Some(g) = &inner.grad else { continue };
            e.sgd_step(&inner.data, g, vel, self.lr, self.momentum);
        }
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
}

// ------------------------------------------------------------------ Adam

/// Adam (Kingma & Ba). Set a weight decay to get AdamW (decoupled decay).
///   m = b1*m + (1-b1)*g        v = b2*v + (1-b2)*g^2
///   m_hat = m/(1-b1^t)         v_hat = v/(1-b2^t)
///   w -= lr * m_hat / (sqrt(v_hat) + eps)
pub struct Adam {
    params: Vec<Tensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    m: Vec<Buf>,
    v: Vec<Buf>,
    t: i32,
}

impl Adam {
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self {
        let m = params.iter().map(zeros_like).collect();
        let v = params.iter().map(zeros_like).collect();
        Adam {
            params,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            m,
            v,
            t: 0,
        }
    }

    pub fn with_weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    pub fn step(&mut self) {
        self.t += 1;
        let e = engine();
        let hp = AdamParams {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            bc1: 1.0 - self.beta1.powi(self.t),
            bc2: 1.0 - self.beta2.powi(self.t),
        };
        for i in 0..self.params.len() {
            let inner = self.params[i].0.borrow();
            let Some(g) = &inner.grad else { continue };
            e.adam_step(&inner.data, g, &self.m[i], &self.v[i], hp);
        }
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
}
