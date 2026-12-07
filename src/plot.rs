// src/plot.rs
// Line charts for training curves (uses the `plotters` crate you already have).

use plotters::prelude::*;
use std::error::Error;

/// Plot one or more named curves, e.g.
///   plot_curves("loss.png", "Loss", "loss", &[("train", &train), ("test", &test)])?;
/// The x axis is the index of each value (epoch or batch number).
pub fn plot_curves(
    path: &str,
    title: &str,
    y_desc: &str,
    series: &[(&str, &[f32])],
) -> Result<(), Box<dyn Error>> {
    let max_len = series.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
    if max_len == 0 {
        return Err("nothing to plot: all series are empty".into());
    }

    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (_, s) in series {
        for &v in s.iter().filter(|v| v.is_finite()) {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() {
        return Err("no finite values to plot (loss became NaN or infinite)".into());
    }
    let pad = ((hi - lo) * 0.05).max(1e-6);
    let x_max = (max_len.max(2) - 1) as f32;

    let root = BitMapBackend::new(path, (900, 550)).into_drawing_area();
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 26))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(80)
        .build_cartesian_2d(0f32..x_max, (lo - pad)..(hi + pad))?;

    chart
        .configure_mesh()
        .x_desc("step")
        .y_desc(y_desc)
        .y_label_formatter(&|v| format!("{:.4}", v))
        .draw()?;

    for (i, (name, values)) in series.iter().enumerate() {
        let color = Palette99::pick(i).mix(0.9);
        chart
            .draw_series(LineSeries::new(
                values.iter().enumerate().map(|(x, &y)| (x as f32, y)),
                color.stroke_width(2),
            ))?
            .label(*name)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2))
            });
    }

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()?;

    root.present()?;
    println!("Saved plot to '{}'", path);
    Ok(())
}
