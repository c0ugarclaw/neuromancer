use neuromancer::dataset::Dataset;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Load raw CSV (has_headers = false for MNIST)
    let raw = Dataset::from_csv("D:/rust_code/neuromancer/data/mnist_train.csv", false)?;

    // 2. Assign column 0 as the target label
    let data = raw.set_target(0)?;
    data.head(5);

    // 3. Visualize full dataset distribution
    data.target_distribution();
    data.plot_target_distribution("target_dist.png")?;
    data.plot_feature_distribution(400, 20, "pixel_400_dist.png")?;

    // 4. Split into 80% training and 20% testing sets
    let (train, test) = data.split(0.8);

    // Verify the split datasets
    train.head(5);
    train.target_distribution();
    test.target_distribution();

    Ok(())
}
