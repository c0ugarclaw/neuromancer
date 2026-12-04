use csv::ReaderBuilder;
use ndarray::{Array2, Axis, s};
use plotters::prelude::*;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Dataset {
    pub features: Array2<f32>,
    pub targets: Array2<f32>,
}

impl Dataset {
    /// Step 1: Read the raw CSV into `features` first (with `targets` initially empty).
    /// Set `has_headers` to `false` for headerless files like raw MNIST CSVs.
    pub fn from_csv(path: impl AsRef<Path>, has_headers: bool) -> Result<Self, Box<dyn Error>> {
        let mut reader = ReaderBuilder::new()
            .has_headers(has_headers)
            .from_path(path)?;

        let mut raw_data = Vec::new();
        let mut row_count = 0;
        let mut col_count = None;

        for (row_idx, result) in reader.records().enumerate() {
            let record = result?;
            match col_count {
                None => col_count = Some(record.len()),
                Some(expected) if record.len() != expected => {
                    return Err(format!(
                        "Row {} has {} columns, expected {}",
                        row_idx + 1,
                        record.len(),
                        expected
                    )
                    .into());
                }
                _ => {}
            }

            for (col_idx, value) in record.iter().enumerate() {
                let number: f32 = value.trim().parse().map_err(|e| {
                    format!(
                        "Parse error at row {}, col {}: {}",
                        row_idx + 1,
                        col_idx + 1,
                        e
                    )
                })?;
                raw_data.push(number);
            }
            row_count += 1;
        }

        let cols = col_count.ok_or("CSV contains no data rows")?;
        let features = Array2::from_shape_vec((row_count, cols), raw_data)?;
        let targets = Array2::zeros((row_count, 0)); // Empty until `set_target` is called

        println!("Dataset loaded: {} rows x {} columns", row_count, cols);

        Ok(Self { features, targets })
    }

    /// Step 2: Manually pick which column index becomes `targets` (and remove it from `features`).
    pub fn set_target(self, target_col: usize) -> Result<Self, Box<dyn Error>> {
        let total_cols = self.features.ncols();
        if target_col >= total_cols {
            return Err(format!(
                "target_col {} is out of bounds (dataset has {} columns: 0..{})",
                target_col,
                total_cols,
                total_cols.saturating_sub(1)
            )
            .into());
        }

        // Extract the chosen column as (rows, 1)
        let targets = self
            .features
            .column(target_col)
            .insert_axis(Axis(1))
            .to_owned();

        // Keep all other columns as features
        let feature_indices: Vec<usize> = (0..total_cols).filter(|&i| i != target_col).collect();
        let features = self.features.select(Axis(1), &feature_indices);

        println!(
            "Target assigned to column {} | Features: {} cols, Targets: {} col",
            target_col,
            features.ncols(),
            targets.ncols()
        );

        Ok(Self { features, targets })
    }

    pub fn head(&self, n: usize) {
        let total_rows = self.features.nrows();
        let feat_cols = self.features.ncols();
        let has_targets = self.targets.ncols() > 0;
        let rows_to_show = n.min(total_rows);

        if rows_to_show == 0 {
            println!("Dataset is empty.");
            return;
        }

        let truncate_cols = feat_cols > 6;
        let visible_cols: Vec<usize> = if truncate_cols {
            vec![0, 1, 2, 3, feat_cols - 2, feat_cols - 1]
        } else {
            (0..feat_cols).collect()
        };

        // Header
        print!("{:<6}", "row");
        for (idx, &col) in visible_cols.iter().enumerate() {
            if truncate_cols && idx == 4 {
                print!("{:>6}", "...");
            }
            print!("{:>10}", format!("col_{}", col));
        }
        if has_targets {
            print!(" | {:>10}", "target");
        }
        println!();

        // Divider
        let divider_len = 6
            + visible_cols.len() * 10
            + if truncate_cols { 6 } else { 0 }
            + if has_targets { 13 } else { 0 };
        println!("{}", "-".repeat(divider_len));

        // Rows
        for r in 0..rows_to_show {
            print!("{:<6}", r);
            for (idx, &col) in visible_cols.iter().enumerate() {
                if truncate_cols && idx == 4 {
                    print!("{:>6}", "...");
                }
                print!("{:>10.2}", self.features[[r, col]]);
            }
            if has_targets {
                print!(" | {:>10.2}", self.targets[[r, 0]]);
            }
            println!();
        }

        println!(
            "\nShowing {} of {} rows ({} features, {} target)\n",
            rows_to_show,
            total_rows,
            feat_cols,
            self.targets.ncols()
        );
    }

    pub fn split(&self, train_ratio: f32) -> (Self, Self) {
        assert!(
            (0.0..=1.0).contains(&train_ratio),
            "train_ratio must be between 0.0 and 1.0"
        );
        let total_rows = self.features.nrows();
        let split_idx = (total_rows as f32 * train_ratio).round() as usize;

        let train = Self {
            features: self.features.slice(s![..split_idx, ..]).to_owned(),
            targets: self.targets.slice(s![..split_idx, ..]).to_owned(),
        };

        let test = Self {
            features: self.features.slice(s![split_idx.., ..]).to_owned(),
            targets: self.targets.slice(s![split_idx.., ..]).to_owned(),
        };

        println!("===== Data Splitting Summary =====");
        println!("Splitting ratio (Train/Test): {}\n", train_ratio);
        println!("==== Training Data ====");
        println!("Feature count: {}", train.features.ncols());
        println!("Sample count: {}\n", train.features.nrows());

        println!("==== Testing Data ====");
        println!("Feature count: {}", test.features.ncols());
        println!("Sample count: {}\n", test.features.nrows());

        (train, test)
    }

    // =========================================================================
    // DATA DISTRIBUTION VISUALIZATION
    // =========================================================================

    /// Prints an instant ASCII bar chart of the target class distribution in the terminal.
    pub fn target_distribution(&self) {
        if self.targets.ncols() == 0 || self.targets.nrows() == 0 {
            println!("No target column assigned yet. Call `.set_target(col)` first.");
            return;
        }

        let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
        for &val in self.targets.iter() {
            *counts.entry(val.round() as i64).or_insert(0) += 1;
        }

        let total = self.targets.nrows() as f32;
        let max_count = counts.values().copied().max().unwrap_or(1) as f32;
        let bar_width = 35.0;

        println!("===== Target Class Distribution =====");
        for (label, count) in &counts {
            let pct = (*count as f32 / total) * 100.0;
            let filled = ((*count as f32 / max_count) * bar_width).round() as usize;
            let bar = "█".repeat(filled);
            println!(
                "Class {:>3} | {:>6} ({:>5.1}%) | {}",
                label, count, pct, bar
            );
        }
        println!("Total samples: {}\n", self.targets.nrows());
    }

    /// Saves a PNG bar chart of the target class distribution.
    pub fn plot_target_distribution(&self, output_path: &str) -> Result<(), Box<dyn Error>> {
        if self.targets.ncols() == 0 {
            return Err("No target column assigned. Call `.set_target(col)` first.".into());
        }

        let mut counts: BTreeMap<i64, u32> = BTreeMap::new();
        for &val in self.targets.iter() {
            *counts.entry(val.round() as i64).or_insert(0) += 1;
        }

        let entries: Vec<(i64, u32)> = counts.into_iter().collect();
        let max_count = entries.iter().map(|&(_, c)| c).max().unwrap_or(1);

        let root = BitMapBackend::new(output_path, (800, 500)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption("Target Class Distribution", ("sans-serif", 26))
            .margin(20)
            .x_label_area_size(40)
            .y_label_area_size(60)
            .build_cartesian_2d(
                (0..entries.len()).into_segmented(),
                0u32..(max_count + max_count / 10 + 1),
            )?;

        chart
            .configure_mesh()
            .x_desc("Class Label")
            .y_desc("Sample Count")
            .x_label_formatter(&|seg| match seg {
                SegmentValue::CenterOf(idx) | SegmentValue::Exact(idx) => entries
                    .get(*idx)
                    .map(|(lbl, _)| lbl.to_string())
                    .unwrap_or_default(),
                _ => String::new(),
            })
            .draw()?;

        chart.draw_series(
            Histogram::vertical(&chart)
                .style(GREEN.mix(0.75).filled())
                .margin(10)
                .data(entries.iter().enumerate().map(|(i, &(_, c))| (i, c))),
        )?;

        root.present()?;
        println!("Saved target distribution plot to '{}'", output_path);
        Ok(())
    }

    /// Saves a PNG histogram of any feature column (`col_idx`) with `bins` buckets.
    pub fn plot_feature_distribution(
        &self,
        col_idx: usize,
        bins: usize,
        output_path: &str,
    ) -> Result<(), Box<dyn Error>> {
        let feat_cols = self.features.ncols();
        if col_idx >= feat_cols {
            return Err(format!(
                "col_idx {} out of bounds (dataset has {} feature columns)",
                col_idx, feat_cols
            )
            .into());
        }
        assert!(bins > 0, "bins must be greater than 0");

        let col = self.features.column(col_idx);
        let min_val = col.iter().copied().fold(f32::INFINITY, f32::min);
        let max_val = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let span = if (max_val - min_val).abs() < f32::EPSILON {
            1.0
        } else {
            max_val - min_val
        };
        let bin_width = span / bins as f32;

        let mut counts = vec![0u32; bins];
        for &v in col.iter() {
            let mut idx = ((v - min_val) / bin_width).floor() as usize;
            if idx >= bins {
                idx = bins - 1;
            }
            counts[idx] += 1;
        }

        let max_count = counts.iter().copied().max().unwrap_or(1);

        let root = BitMapBackend::new(output_path, (800, 500)).into_drawing_area();
        root.fill(&WHITE)?;

        let mut chart = ChartBuilder::on(&root)
            .caption(
                format!("Feature {} Distribution ({} bins)", col_idx, bins),
                ("sans-serif", 26),
            )
            .margin(20)
            .x_label_area_size(40)
            .y_label_area_size(60)
            .build_cartesian_2d(
                min_val..(min_val + span),
                0u32..(max_count + max_count / 10 + 1),
            )?;

        chart
            .configure_mesh()
            .x_desc(format!("col_{} value", col_idx))
            .y_desc("Frequency")
            .draw()?;

        chart.draw_series((0..bins).map(|i| {
            let x0 = min_val + i as f32 * bin_width;
            let x1 = x0 + bin_width;
            let y1 = counts[i];
            let mut bar = Rectangle::new([(x0, 0), (x1, y1)], BLUE.mix(0.75).filled());
            bar.set_margin(0, 0, 1, 1);
            bar
        }))?;

        root.present()?;
        println!(
            "Saved feature {} distribution plot to '{}'",
            col_idx, output_path
        );
        Ok(())
    }
}
