// examples/mnist.rs
// Headerless CSV: label in column 0, then 784 pixel values (0-255) per row.
//
// Run:  cargo run --release --example mnist -- path/to/mnist_train.csv
//
// Produces:  mnist_model.nmcr   trained weights
//            loss_epochs.png    train vs test loss per epoch
//            loss_batches.png   training loss for every mini-batch

use neuromancer::dataset::Dataset;
use neuromancer::nn::loss::{accuracy, cross_entropy};
use neuromancer::nn::{Linear, Module, ReLU, Sequential};
use neuromancer::optim::Adam;
use neuromancer::plot::plot_curves;
use neuromancer::rng::Rng;
use neuromancer::serialize;
use neuromancer::Tensor;
use std::error::Error;

fn build_model(rng: &mut Rng) -> Sequential {
    Sequential::new(vec![
        Box::new(Linear::new(784, 128, rng)),
        Box::new(ReLU),
        Box::new(Linear::new(128, 10, rng)),
    ])
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .expect("usage: cargo run --release --example mnist -- <csv path>");

    let mut rng = Rng::new(7);

    let data = Dataset::from_csv(&path, false)?
        .set_target(0)?
        .scale_features(1.0 / 255.0)
        .shuffled(&mut rng);
    data.target_distribution();
    let (train, test) = data.split(0.8);

    let model = build_model(&mut rng);
    let mut opt = Adam::new(model.parameters(), 1e-3);

    let x_test = Tensor::from_array2(test.features.clone(), false);
    let y_test = Tensor::from_array2(test.targets.clone(), false);

    let mut batch_losses: Vec<f32> = Vec::new();
    let mut train_losses: Vec<f32> = Vec::new();
    let mut test_losses: Vec<f32> = Vec::new();

    for epoch in 1..=30 {
        let batches = train.batches(64, Some(&mut rng));
        let n_batches = batches.len();
        let mut total = 0.0f64; // f64 accumulator keeps the 8 printed decimals honest

        for (x, y) in batches {
            opt.zero_grad();
            let loss = cross_entropy(&model.forward(&x), &y);
            loss.backward();
            opt.step();

            batch_losses.push(loss.item());
            total += loss.item() as f64;
        }

        let train_loss = total / n_batches as f64;
        let logits = model.forward(&x_test);
        let test_loss = cross_entropy(&logits, &y_test).item();
        let acc = accuracy(&logits, &y_test);

        train_losses.push(train_loss as f32);
        test_losses.push(test_loss);

        println!(
            "epoch {epoch} | train loss {:.8} | test loss {:.8} | test accuracy {:.2}%",
            train_loss,
            test_loss,
            acc * 100.0
        );
    }

    // Plots
    plot_curves(
        "loss_epochs.png",
        "Loss per epoch",
        "cross-entropy",
        &[("train", &train_losses), ("test", &test_losses)],
    )?;
    plot_curves(
        "loss_batches.png",
        "Training loss per batch",
        "cross-entropy",
        &[("train (batch)", &batch_losses)],
    )?;

    // Save weights
    serialize::save(&model, "mnist_model.nmcr")?;
    println!("Saved model to 'mnist_model.nmcr'");

    Ok(())
}
