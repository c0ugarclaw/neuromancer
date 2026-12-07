// src/tensor.rs
//
// A Tensor is a cheap-to-clone handle (Rc) around a device buffer plus what
// autograd needs: its gradient, its parents, and a closure that pushes
// gradients back to those parents. The data lives wherever the compute engine
// put it (CUDA, wgpu or CPU) and only comes back to the host when you call
// `.data()`, `.grad()` or `.item()`.
//
// Cargo.toml needs:  ndarray = "0.16"

use crate::device::{engine, BinOp, Buf, UnOp};
use ndarray::{ArrayD, IxDyn};
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

/// Given the gradient flowing into a node, return one gradient per parent.
pub type BackwardFn = Box<dyn Fn(&Buf) -> Vec<Buf>>;

pub struct Inner {
    pub data: Buf,
    pub grad: Option<Buf>,
    pub requires_grad: bool,
    pub parents: Vec<Tensor>,
    pub backward_fn: Option<BackwardFn>,
}

#[derive(Clone)]
pub struct Tensor(pub Rc<RefCell<Inner>>);

impl Tensor {
    // ---------------------------------------------------------------- creation

    /// Upload host data to the compute device.
    pub fn new(data: ArrayD<f32>, requires_grad: bool) -> Self {
        Self::from_buf(engine().upload(&data), requires_grad)
    }

    pub fn from_buf(data: Buf, requires_grad: bool) -> Self {
        Tensor(Rc::new(RefCell::new(Inner {
            data,
            grad: None,
            requires_grad,
            parents: vec![],
            backward_fn: None,
        })))
    }

    /// Bridge from your Dataset: `Tensor::from_array2(ds.features.clone(), false)`
    pub fn from_array2(a: ndarray::Array2<f32>, requires_grad: bool) -> Self {
        Self::new(a.into_dyn(), requires_grad)
    }

    pub fn zeros(shape: &[usize], requires_grad: bool) -> Self {
        Self::from_buf(engine().zeros(shape), requires_grad)
    }

    /// Build the output node of an op and wire it into the graph.
    pub fn from_op(data: Buf, parents: Vec<Tensor>, f: BackwardFn) -> Self {
        let requires_grad = parents.iter().any(|p| p.0.borrow().requires_grad);
        let t = Tensor::from_buf(data, requires_grad);
        if requires_grad {
            let mut inner = t.0.borrow_mut();
            inner.parents = parents;
            inner.backward_fn = Some(f);
        }
        t
    }

    // --------------------------------------------------------------- accessors

    /// The device buffer (a cheap Rc clone).
    pub fn buf(&self) -> Buf {
        self.0.borrow().data.clone()
    }

    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow().data.shape.clone()
    }

    /// Copy the values to the host. Synchronizes with the device.
    pub fn data(&self) -> ArrayD<f32> {
        engine().download(&self.0.borrow().data)
    }

    /// Copy the gradient to the host (None before `backward()`).
    pub fn grad(&self) -> Option<ArrayD<f32>> {
        self.0.borrow().grad.as_ref().map(|g| engine().download(g))
    }

    /// Replace the values (same shape), e.g. when loading saved weights.
    pub fn set_data(&self, values: &ArrayD<f32>) {
        let mut inner = self.0.borrow_mut();
        assert_eq!(inner.data.shape, values.shape(), "set_data: shape mismatch");
        inner.data = engine().upload(values);
    }

    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    /// The first element, handy for reading a scalar loss. Synchronizes with the device.
    pub fn item(&self) -> f32 {
        *self.data().iter().next().unwrap()
    }

    // --------------------------------------------------------------------- ops

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "add: shape mismatch");
        let out = engine().binary(BinOp::Add, &self.buf(), &other.buf());
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(|g| vec![g.clone(), g.clone()]),
        )
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "sub: shape mismatch");
        let e = engine();
        let out = e.binary(BinOp::Sub, &self.buf(), &other.buf());
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| vec![g.clone(), e.unary(UnOp::Scale, g, -1.0)]),
        )
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "mul: shape mismatch");
        let e = engine();
        let (a, b) = (self.buf(), other.buf());
        let out = e.binary(BinOp::Mul, &a, &b);
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| vec![e.binary(BinOp::Mul, g, &b), e.binary(BinOp::Mul, g, &a)]),
        )
    }

    /// Multiply every element by a constant.
    pub fn scale(&self, k: f32) -> Tensor {
        let e = engine();
        let out = e.unary(UnOp::Scale, &self.buf(), k);
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![e.unary(UnOp::Scale, g, k)]),
        )
    }

    pub fn relu(&self) -> Tensor {
        let e = engine();
        let x = self.buf();
        let out = e.unary(UnOp::Relu, &x, 0.0);
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![e.binary(BinOp::ReluGrad, g, &x)]),
        )
    }

    pub fn sigmoid(&self) -> Tensor {
        let e = engine();
        let out = e.unary(UnOp::Sigmoid, &self.buf(), 0.0);
        let y = out.clone();
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![e.binary(BinOp::SigmoidGrad, g, &y)]),
        )
    }

    pub fn tanh(&self) -> Tensor {
        let e = engine();
        let out = e.unary(UnOp::Tanh, &self.buf(), 0.0);
        let y = out.clone();
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![e.binary(BinOp::TanhGrad, g, &y)]),
        )
    }

    pub fn sum(&self) -> Tensor {
        let e = engine();
        let shape = self.shape();
        let out = e.sum_all(&self.buf());
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![e.broadcast(g, &shape)]),
        )
    }

    /// 2-D matrix multiply: [m, k] x [k, n] -> [m, n]
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let e = engine();
        let (a, b) = (self.buf(), other.buf());
        let out = e.matmul(&a, &b, false, false);
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                vec![
                    e.matmul(g, &b, false, true), // dA = G . B^T
                    e.matmul(&a, g, true, false), // dB = A^T . G
                ]
            }),
        )
    }

    /// self: [batch, n], bias: [n]. The backward pass sums over the batch.
    pub fn add_bias(&self, bias: &Tensor) -> Tensor {
        let s = self.shape();
        assert!(
            s.len() == 2 && bias.shape() == vec![s[1]],
            "add_bias: expected [batch, n] + [n]"
        );
        let e = engine();
        let out = e.add_bias(&self.buf(), &bias.buf());
        Tensor::from_op(
            out,
            vec![self.clone(), bias.clone()],
            Box::new(move |g| vec![g.clone(), e.sum_rows(g)]),
        )
    }

    // ---------------------------------------------------------------- autograd

    pub fn backward(&self) {
        let e = engine();
        let mut order = vec![];
        visit(self, &mut HashSet::new(), &mut order);

        let seed = e.upload(&ArrayD::ones(IxDyn(&self.shape())));
        self.0.borrow_mut().grad = Some(seed);

        for node in order.iter().rev() {
            // Compute parent gradients while holding only an immutable borrow.
            let (parents, grads) = {
                let inner = node.0.borrow();
                let (Some(g), Some(f)) = (&inner.grad, &inner.backward_fn) else {
                    continue;
                };
                (inner.parents.clone(), f(g))
            };
            for (p, pg) in parents.iter().zip(grads) {
                let mut pi = p.0.borrow_mut();
                if !pi.requires_grad {
                    continue;
                }
                pi.grad = Some(match pi.grad.take() {
                    Some(existing) => e.binary(BinOp::Add, &existing, &pg), // accumulate, never overwrite
                    None => pg,
                });
            }
        }
    }
}

/// Depth-first topological sort: parents are pushed before children.
fn visit(t: &Tensor, seen: &mut HashSet<*const RefCell<Inner>>, order: &mut Vec<Tensor>) {
    if !seen.insert(Rc::as_ptr(&t.0)) {
        return;
    }
    let parents = t.0.borrow().parents.clone();
    for p in &parents {
        visit(p, seen, order);
    }
    order.push(t.clone());
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr1;

    #[test]
    fn square_relu_sum() {
        // f(x) = sum(relu(x * x))  =>  df/dx = 2x
        // Also checks gradient accumulation: x is a parent of mul twice.
        let x = Tensor::new(arr1(&[0.5, -1.0, 2.0]).into_dyn(), true);
        x.mul(&x).relu().sum().backward();
        let g = x.grad().unwrap();
        for (got, want) in g.iter().zip([1.0, -2.0, 4.0]) {
            assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
        }
    }

    #[test]
    fn matmul_grads() {
        let a = Tensor::new(ndarray::arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn(), true);
        let b = Tensor::new(ndarray::arr2(&[[1.0, 0.0], [0.0, 1.0]]).into_dyn(), true);
        a.matmul(&b).sum().backward();
        // dA = ones . B^T = ones (B is identity); dB = A^T . ones
        let da: Vec<f32> = a.grad().unwrap().iter().cloned().collect();
        let db: Vec<f32> = b.grad().unwrap().iter().cloned().collect();
        for (got, want) in da.iter().zip([1.0; 4]) {
            assert!((got - want).abs() < 1e-4);
        }
        for (got, want) in db.iter().zip([4.0, 4.0, 6.0, 6.0]) {
            assert!((got - want).abs() < 1e-4);
        }
    }
}
