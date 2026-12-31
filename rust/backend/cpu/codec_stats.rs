//! Order statistics shared by native codec training and maintenance.

use anyhow::{ensure, Result};
use std::cmp::Ordering;

pub struct BucketParameters {
    pub cutoffs: Vec<f32>,
    pub weights: Vec<f32>,
}

/// Compute the interleaved cutoff and midpoint quantiles of held-out residuals.
/// The input is reordered by selection, without allocating a second sample.
pub fn residual_buckets(samples: &mut [f32], nbits: u8) -> Result<BucketParameters> {
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
    let count = 1 << nbits;
    let quantiles: Vec<_> = (1..2 * count)
        .map(|index| index as f32 / (2 * count) as f32)
        .collect();
    let values = linear_quantiles(samples, &quantiles)?;
    let cutoffs = values.iter().copied().skip(1).step_by(2).collect();
    let weights = values.into_iter().step_by(2).collect();
    Ok(BucketParameters { cutoffs, weights })
}

/// Fit residual bucket cutoffs and conditional bucket means `w_b = E[r | r in b]`.
///
/// - For `nbits == 1`, uses the 1-bit Lloyd-Max split at `0.0` with negative
///   (`r <= 0.0`) and positive (`r > 0.0`) conditional means.
/// - For `nbits in {2, 4}`, fits equal-mass quantile cutoffs and computes each
///   bucket's conditional mean over the held-out sample.
pub fn conditional_bucket_means(samples: &mut [f32], nbits: u8) -> Result<BucketParameters> {
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
    ensure!(!samples.is_empty(), "Quantiles require a nonempty sample");
    let count = 1usize << nbits;
    let (cutoffs, fallback_weights) = if nbits == 1 {
        (vec![0.0f32], vec![0.0f32, 0.0f32])
    } else {
        let quantiles: Vec<f32> = (1..2 * count)
            .map(|index| index as f32 / (2 * count) as f32)
            .collect();
        let values = linear_quantiles(samples, &quantiles)?;
        let cutoffs: Vec<f32> = values.iter().copied().skip(1).step_by(2).collect();
        let mids: Vec<f32> = values.into_iter().step_by(2).collect();
        (cutoffs, mids)
    };
    let mut sums = vec![0.0f64; count];
    let mut counts = vec![0usize; count];
    for &value in samples.iter() {
        if !value.is_finite() {
            continue;
        }
        let bucket = cutoffs.partition_point(|&c| c < value);
        sums[bucket] += f64::from(value);
        counts[bucket] += 1;
    }
    let weights = (0..count)
        .map(|b| {
            if counts[b] > 0 {
                (sums[b] / counts[b] as f64) as f32
            } else {
                fallback_weights[b]
            }
        })
        .collect();
    Ok(BucketParameters { cutoffs, weights })
}

/// FP32 rank calculation and linear interpolation match the codec's reference
/// quantile semantics. The sort can be limited to the requested order statistics.
pub fn linear_quantiles(samples: &mut [f32], quantiles: &[f32]) -> Result<Vec<f32>> {
    ensure!(!samples.is_empty(), "Quantiles require a nonempty sample");
    ensure!(
        samples.len() <= (1 << 24),
        "Sample exceeds the FP32 quantile size limit"
    );
    ensure!(
        quantiles.iter().all(|q| (0.0..=1.0).contains(q)),
        "Quantiles must be in [0, 1]"
    );
    if samples.iter().any(|value| value.is_nan()) {
        return Ok(vec![f32::NAN; quantiles.len()]);
    }

    let max_rank = (samples.len() - 1) as f32;
    let ranks: Vec<_> = quantiles.iter().map(|q| q * max_rank).collect();
    let mut order: Vec<_> = ranks
        .iter()
        .flat_map(|rank| [rank.floor() as usize, rank.ceil() as usize])
        .collect();
    order.sort_unstable();
    order.dedup();
    let mut values = vec![0.0; order.len()];
    select_ranks(samples, 0, &order, &mut values);
    Ok(ranks
        .into_iter()
        .map(|rank| {
            let lower_rank = rank.floor() as usize;
            let upper_rank = rank.ceil() as usize;
            let lower = values[order.binary_search(&lower_rank).unwrap()];
            let upper = values[order.binary_search(&upper_rank).unwrap()];
            let weight = rank.fract();
            let difference = upper - lower;
            if weight < 0.5 {
                lower + weight * difference
            } else {
                upper + (weight - 1.0) * difference
            }
        })
        .collect())
}

fn select_ranks(values: &mut [f32], offset: usize, ranks: &[usize], out: &mut [f32]) {
    if ranks.is_empty() {
        return;
    }
    let middle = ranks.len() / 2;
    let rank = ranks[middle];
    let (left, value, right) = values.select_nth_unstable_by(rank - offset, f32::total_cmp);
    out[middle] = *value;
    select_ranks(left, offset, &ranks[..middle], &mut out[..middle]);
    select_ranks(
        right,
        rank + 1,
        &ranks[middle + 1..],
        &mut out[middle + 1..],
    );
}

/// The 75th-percentile nearest rank used by build and full compaction.
pub fn nearest_rank_75(norms: &mut [f32]) -> Result<f32> {
    ensure!(!norms.is_empty(), "Threshold requires a nonempty sample");
    let rank = norms.len() - norms.len() / 4 - 1;
    let (_, value, _) = norms.select_nth_unstable_by(rank, |a, b| {
        a.partial_cmp(b)
            .unwrap_or_else(|| match (a.is_nan(), b.is_nan()) {
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                _ => Ordering::Equal,
            })
    });
    Ok(*value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_interpolation_is_distinct_from_nearest_rank_threshold() -> Result<()> {
        let source = [0.25, 1.25, -0.5, 0.25, 1.0, -0.75];
        let buckets = residual_buckets(&mut source.clone(), 2)?;
        assert_eq!(buckets.cutoffs, [-0.3125, 0.25, 0.8125]);
        assert_eq!(buckets.weights, [-0.59375, 0.15625, 0.34375, 1.09375]);
        assert_eq!(nearest_rank_75(&mut source.clone())?, 1.0);
        let mut sample = [2.0, 1.0, 4.0, 3.0];
        assert_eq!(nearest_rank_75(&mut sample)?, 3.0);
        assert_eq!(
            linear_quantiles(&mut sample, &[0.75, 0.0, 0.75, 1.0])?,
            [3.25, 1.0, 3.25, 4.0]
        );
        assert_eq!(nearest_rank_75(&mut [3.0])?, 3.0);
        assert!(nearest_rank_75(&mut []).is_err());
        assert!(linear_quantiles(&mut sample, &[f32::NAN]).is_err());
        assert!(linear_quantiles(&mut [0.0, f32::NAN], &[0.0])?[0].is_nan());
        assert!(linear_quantiles(&mut [1.0, 2.0, f32::INFINITY], &[0.75])?[0].is_nan());
        Ok(())
    }
}
