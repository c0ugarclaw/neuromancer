// src/tensor.rs
//
// Cargo.toml needs:  ndarray = "0.16"
//
// A Tensor is a cheap-to-clone handle (Rc) around an ndarray plus the
// bookkeeping autograd needs: its gradient, its parents, and a closure that
// knows how to push gradients back to those parents.

use ndarray::{ArrayD, Axis, Ix2, IxDyn};
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

/// Given the gradient flowing into a node, return one gradient per parent.
pub type BackwardFn = Box<dyn Fn(&ArrayD<f32>) -> Vec<ArrayD<f32>>>;

pub struct Inner {
    pub data: ArrayD<f32>,
    pub grad: Option<ArrayD<f32>>,
    pub requires_grad: bool,
    pub parents: Vec<Tensor>,
    pub backward_fn: Option<BackwardFn>,
}

#[derive(Clone)]
pub struct Tensor(pub Rc<RefCell<Inner>>);

impl Tensor {
    // ---------------------------------------------------------------- creation

    pub fn new(data: ArrayD<f32>, requires_grad: bool) -> Self {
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
        Self::new(ArrayD::zeros(IxDyn(shape)), requires_grad)
    }

    /// Build the output node of an op and wire it into the graph.
    pub fn from_op(data: ArrayD<f32>, parents: Vec<Tensor>, f: BackwardFn) -> Self {
        let requires_grad = parents.iter().any(|p| p.0.borrow().requires_grad);
        let t = Tensor::new(data, requires_grad);
        if requires_grad {
            let mut inner = t.0.borrow_mut();
            inner.parents = parents;
            inner.backward_fn = Some(f);
        }
        t
    }

    // --------------------------------------------------------------- accessors

    pub fn data(&self) -> ArrayD<f32> {
        self.0.borrow().data.clone()
    }
    pub fn grad(&self) -> Option<ArrayD<f32>> {
        self.0.borrow().grad.clone()
    }
    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow().data.shape().to_vec()
    }
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    /// The first element, handy for reading a scalar loss.
    pub fn item(&self) -> f32 {
        *self.0.borrow().data.iter().next().unwrap()
    }

    // --------------------------------------------------------------------- ops

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "add: shape mismatch");
        let out = &self.data() + &other.data();
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(|g| vec![g.clone(), g.clone()]),
        )
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "mul: shape mismatch");
        let (a, b) = (self.data(), other.data());
        let out = &a * &b;
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| vec![g * &b, g * &a]),
        )
    }

    pub fn relu(&self) -> Tensor {
        let a = self.data();
        let out = a.mapv(|x| x.max(0.0));
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let mask = a.mapv(|x| if x > 0.0 { 1.0 } else { 0.0 });
                vec![g * &mask]
            }),
        )
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "sub: shape mismatch");
        let out = &self.data() - &other.data();
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(|g| vec![g.clone(), g.mapv(|x| -x)]),
        )
    }

    /// Multiply every element by a constant.
    pub fn scale(&self, k: f32) -> Tensor {
        let out = self.data().mapv(|x| x * k);
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.mapv(|x| x * k)]),
        )
    }

    pub fn sigmoid(&self) -> Tensor {
        let out = self.data().mapv(|x| 1.0 / (1.0 + (-x).exp()));
        let saved = out.clone();
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let d = saved.mapv(|s| s * (1.0 - s));
                vec![g * &d]
            }),
        )
    }

    pub fn tanh(&self) -> Tensor {
        let out = self.data().mapv(|x| x.tanh());
        let saved = out.clone();
        Tensor::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let d = saved.mapv(|t| 1.0 - t * t);
                vec![g * &d]
            }),
        )
    }

    pub fn sum(&self) -> Tensor {
        let shape = self.shape();
        let s = self.data().sum();
        Tensor::from_op(
            ArrayD::from_elem(IxDyn(&[1]), s),
            vec![self.clone()],
            Box::new(move |g| {
                let g0 = *g.iter().next().unwrap();
                vec![ArrayD::from_elem(IxDyn(&shape), g0)]
            }),
        )
    }

    /// 2-D matrix multiply: [m, k] x [k, n] -> [m, n]
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let a = self
            .data()
            .into_dimensionality::<Ix2>()
            .expect("matmul: lhs must be 2-D");
        let b = other
            .data()
            .into_dimensionality::<Ix2>()
            .expect("matmul: rhs must be 2-D");
        assert_eq!(a.ncols(), b.nrows(), "matmul: inner dimensions differ");
        let out = a.dot(&b).into_dyn();
        Tensor::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let g2 = g.view().into_dimensionality::<Ix2>().unwrap();
                let da = g2.dot(&b.t()); // dA = G . B^T
                let db = a.t().dot(&g2); // dB = A^T . G
                vec![da.into_dyn(), db.into_dyn()]
            }),
        )
    }

    /// self: [batch, n], bias: [n]. ndarray broadcasts the add for us;
    /// the backward pass sums over the batch axis.
    pub fn add_bias(&self, bias: &Tensor) -> Tensor {
        let out = &self.data() + &bias.data();
        Tensor::from_op(
            out,
            vec![self.clone(), bias.clone()],
            Box::new(|g| vec![g.clone(), g.sum_axis(Axis(0))]),
        )
    }

    // ---------------------------------------------------------------- autograd

    pub fn backward(&self) {
        let mut order = vec![];
        visit(self, &mut HashSet::new(), &mut order);

        let shape = self.shape();
        self.0.borrow_mut().grad = Some(ArrayD::ones(IxDyn(&shape)));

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
                    Some(existing) => existing + pg, // accumulate, never overwrite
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
            assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
        }
    }

    #[test]
    fn matmul_grads() {
        let a = Tensor::new(ndarray::arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn(), true);
        let b = Tensor::new(ndarray::arr2(&[[1.0, 0.0], [0.0, 1.0]]).into_dyn(), true);
        a.matmul(&b).sum().backward();
        // dA = ones . B^T = ones (B is identity); dB = A^T . ones
        assert_eq!(
            a.grad().unwrap().iter().cloned().collect::<Vec<_>>(),
            vec![1.0; 4]
        );
        assert_eq!(
            b.grad().unwrap().iter().cloned().collect::<Vec<_>>(),
            vec![4.0, 4.0, 6.0, 6.0]
        );
    }
}
