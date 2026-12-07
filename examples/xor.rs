// examples/xor.rs
// Run:  cargo run --release --example xor

use ndarray::arr2;
use neuromancer::Tensor;
use neuromancer::nn::loss::mse;
use neuromancer::nn::{Linear, Module, ReLU, Sequential};
use neuromancer::optim::Adam;
use neuromancer::rng::Rng;

fn main() {
    let mut rng = Rng::new(42);

    let model = Sequential::new(vec![
        Box::new(Linear::new(2, 16, &mut rng)),
        Box::new(ReLU),
        Box::new(Linear::new(16, 1, &mut rng)),
    ]);
    let mut opt = Adam::new(model.parameters(), 0.01);

    let x = Tensor::from_array2(arr2(&[[0., 0.], [0., 1.], [1., 0.], [1., 1.]]), false);
    let y = Tensor::from_array2(arr2(&[[0.], [1.], [1.], [0.]]), false);

    for epoch in 0..=1000 {
        opt.zero_grad();
        let loss = mse(&model.forward(&x), &y);
        loss.backward();
        opt.step();

        if epoch % 100 == 0 {
            println!("epoch {:>4} | loss {:.6}", epoch, loss.item());
        }
    }

    println!("\ninput -> prediction (target)");
    let pred = model.forward(&x).data();
    let inputs = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let targets = [0, 1, 1, 0];
    for (i, ((a, b), t)) in inputs.iter().zip(targets).enumerate() {
        println!("{a} XOR {b} -> {:.3} ({t})", pred.iter().nth(i).unwrap());
    }
}

