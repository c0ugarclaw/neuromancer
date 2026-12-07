// src/device/cpu.rs
// CPU engine on ndarray. Also the reference the GPU engines are tested against.

use super::{mm_dims, AdamParams, BinOp, Buf, Engine, UnOp};
use ndarray::{Array2, ArrayD, Axis, Ix2, IxDyn, Zip};
use std::cell::{Ref, RefCell};

pub struct Cpu;

type Cell = RefCell<ArrayD<f32>>;

fn cell(b: &Buf) -> &Cell {
    b.downcast::<Cell>()
}
fn get(b: &Buf) -> Ref<'_, ArrayD<f32>> {
    cell(b).borrow()
}
fn make(a: ArrayD<f32>) -> Buf {
    let shape = a.shape().to_vec();
    Buf::new(shape, RefCell::new(a))
}
fn label_of(v: f32, cols: usize) -> usize {
    (v.round().max(0.0) as usize).min(cols - 1)
}

impl Engine for Cpu {
    fn name(&self) -> String {
        "CPU".to_string()
    }

    fn upload(&self, a: &ArrayD<f32>) -> Buf {
        make(a.clone())
    }
    fn download(&self, b: &Buf) -> ArrayD<f32> {
        get(b).clone()
    }
    fn zeros(&self, shape: &[usize]) -> Buf {
        make(ArrayD::zeros(IxDyn(shape)))
    }

    fn binary(&self, op: BinOp, a: &Buf, b: &Buf) -> Buf {
        let (x, y) = (get(a), get(b));
        assert_eq!(x.shape(), y.shape(), "binary op: shape mismatch");
        make(Zip::from(&*x).and(&*y).map_collect(|&p, &q| match op {
            BinOp::Add => p + q,
            BinOp::Sub => p - q,
            BinOp::Mul => p * q,
            BinOp::ReluGrad => {
                if q > 0.0 {
                    p
                } else {
                    0.0
                }
            }
            BinOp::SigmoidGrad => p * q * (1.0 - q),
            BinOp::TanhGrad => p * (1.0 - q * q),
        }))
    }

    fn unary(&self, op: UnOp, a: &Buf, k: f32) -> Buf {
        make(get(a).mapv(|x| match op {
            UnOp::Scale => x * k,
            UnOp::Relu => x.max(0.0),
            UnOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            UnOp::Tanh => x.tanh(),
        }))
    }

    fn matmul(&self, a: &Buf, b: &Buf, ta: bool, tb: bool) -> Buf {
        mm_dims(&a.shape, &b.shape, ta, tb);
        let (x, y) = (get(a), get(b));
        let a2 = x.view().into_dimensionality::<Ix2>().unwrap();
        let b2 = y.view().into_dimensionality::<Ix2>().unwrap();
        let a2 = if ta { a2.reversed_axes() } else { a2 };
        let b2 = if tb { b2.reversed_axes() } else { b2 };
        make(a2.dot(&b2).into_dyn())
    }

    fn add_bias(&self, x: &Buf, bias: &Buf) -> Buf {
        make(&*get(x) + &*get(bias))
    }

    fn sum_rows(&self, g: &Buf) -> Buf {
        make(get(g).sum_axis(Axis(0)))
    }

    fn sum_all(&self, a: &Buf) -> Buf {
        make(ArrayD::from_elem(IxDyn(&[1]), get(a).sum()))
    }

    fn broadcast(&self, s: &Buf, shape: &[usize]) -> Buf {
        let s0 = *get(s).iter().next().unwrap();
        make(ArrayD::from_elem(IxDyn(shape), s0))
    }

    fn xent_forward(&self, logits: &Buf, labels: &Buf) -> (Buf, Buf) {
        let lg = get(logits);
        let x = lg
            .view()
            .into_dimensionality::<Ix2>()
            .expect("cross_entropy: logits must be 2-D [batch, classes]");
        let (rows, cols) = x.dim();
        let lb = get(labels);
        let lab: Vec<usize> = lb.iter().map(|&v| label_of(v, cols)).collect();
        assert_eq!(lab.len(), rows, "cross_entropy: one label per row expected");

        let mut probs = Array2::<f32>::zeros((rows, cols));
        let mut loss = 0.0f32;
        for i in 0..rows {
            let max = x.row(i).iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = x.row(i).iter().map(|&v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for j in 0..cols {
                probs[[i, j]] = exps[j] / sum;
            }
            loss -= probs[[i, lab[i]]].max(1e-12).ln();
        }
        loss /= rows as f32;

        (
            make(ArrayD::from_elem(IxDyn(&[1]), loss)),
            make(probs.into_dyn()),
        )
    }

    fn xent_backward(&self, probs: &Buf, labels: &Buf, g: &Buf) -> Buf {
        let pr = get(probs);
        let p2 = pr.view().into_dimensionality::<Ix2>().unwrap();
        let (rows, cols) = p2.dim();
        let lb = get(labels);
        let g0 = *get(g).iter().next().unwrap();

        let mut d = p2.to_owned();
        for (i, &v) in lb.iter().enumerate() {
            d[[i, label_of(v, cols)]] -= 1.0;
        }
        d *= g0 / rows as f32;
        make(d.into_dyn())
    }

    fn sgd_step(&self, w: &Buf, g: &Buf, vel: &Buf, lr: f32, mu: f32) {
        let mut wv = cell(w).borrow_mut();
        let gv = get(g);
        if mu > 0.0 {
            let mut vv = cell(vel).borrow_mut();
            vv.zip_mut_with(&*gv, |v, &g| *v = mu * *v + g);
            wv.zip_mut_with(&*vv, |w, &v| *w -= lr * v);
        } else {
            wv.zip_mut_with(&*gv, |w, &g| *w -= lr * g);
        }
    }

    fn adam_step(&self, w: &Buf, g: &Buf, m: &Buf, v: &Buf, p: AdamParams) {
        let mut wv = cell(w).borrow_mut();
        let gv = get(g);
        let mut mv = cell(m).borrow_mut();
        let mut vv = cell(v).borrow_mut();
        Zip::from(&mut *wv)
            .and(&*gv)
            .and(&mut *mv)
            .and(&mut *vv)
            .for_each(|w, &g, m, v| {
                *m = p.beta1 * *m + (1.0 - p.beta1) * g;
                *v = p.beta2 * *v + (1.0 - p.beta2) * g * g;
                if p.weight_decay > 0.0 {
                    *w -= p.lr * p.weight_decay * *w;
                }
                let m_hat = *m / p.bc1;
                let v_hat = *v / p.bc2;
                *w -= p.lr * m_hat / (v_hat.sqrt() + p.eps);
            });
    }
}
