// src/batch.rs
//
// Extra methods for your Dataset. Rust allows `impl Dataset` in any module of
// the same crate, so dataset.rs stays untouched.

use crate::Tensor;
use crate::dataset::Dataset;
use crate::rng::Rng;
use ndarray::Axis;

impl Dataset {
    /// Split into mini-batches of `batch_size` rows (the last one may be smaller).
    /// Pass `Some(&mut rng)` to shuffle the row order, `None` to keep it.
    pub fn batches(&self, batch_size: usize, rng: Option<&mut Rng>) -> Vec<(Tensor, Tensor)> {
        assert!(batch_size > 0, "batch_size must be > 0");
        let mut idx: Vec<usize> = (0..self.features.nrows()).collect();
        if let Some(rng) = rng {
            rng.shuffle(&mut idx);
        }
        idx.chunks(batch_size)
            .map(|chunk| {
                let x = self.features.select(Axis(0), chunk);
                let y = self.targets.select(Axis(0), chunk);
                (Tensor::from_array2(x, false), Tensor::from_array2(y, false))
            })
            .collect()
    }

    /// Return a copy with rows in random order. Call this before `split()`
    /// if your file is sorted (e.g. by class).
    pub fn shuffled(&self, rng: &mut Rng) -> Dataset {
        let mut idx: Vec<usize> = (0..self.features.nrows()).collect();
        rng.shuffle(&mut idx);
        Dataset {
            features: self.features.select(Axis(0), &idx),
            targets: self.targets.select(Axis(0), &idx),
        }
    }

    /// Multiply every feature by `k`, e.g. `scale_features(1.0 / 255.0)` for pixels.
    pub fn scale_features(mut self, k: f32) -> Dataset {
        self.features.mapv_inplace(|x| x * k);
        self
    }
}
