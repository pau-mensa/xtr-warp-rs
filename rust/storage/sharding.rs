//! Whole-centroid shard boundaries from validated posting offsets.

use anyhow::{ensure, Result};
use std::ops::Range;

#[cfg(any(feature = "cuda", feature = "native-python"))]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SearchDevice {
    Cpu,
    Cuda(usize),
}

#[cfg(any(feature = "cuda", feature = "native-python"))]
impl SearchDevice {
    pub(crate) fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda(_))
    }
}

#[cfg(feature = "native-python")]
impl std::str::FromStr for SearchDevice {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            _ => match name.strip_prefix("cuda:") {
                Some(ordinal) => Ok(Self::Cuda(ordinal.parse()?)),
                None => anyhow::bail!("Unsupported device {name}"),
            },
        }
    }
}

pub fn shard_ratio_sum(ratios: &[f64]) -> Result<f64> {
    ensure!(
        ratios
            .iter()
            .all(|ratio| ratio.is_finite() && *ratio >= 0.0),
        "Device ratios must be finite and nonnegative"
    );
    let total: f64 = ratios.iter().sum();
    ensure!(
        total.is_finite() && total > 0.0,
        "Device ratios must sum to a finite positive number"
    );
    Ok(total)
}

/// Assign contiguous cells to devices in the given order, rounding up to the
/// next cell boundary. Every zero-share device receives an empty shard.
pub fn shard_boundaries(offsets: &[i64], ratios: &[f64]) -> Result<Vec<Range<usize>>> {
    let total_ratio = shard_ratio_sum(ratios)?;
    ensure!(
        offsets.first() == Some(&0) && offsets.is_sorted(),
        "Invalid posting offsets"
    );
    let total_rows = *offsets.last().unwrap();
    if total_rows == 0 {
        return Ok(vec![0..0; ratios.len()]);
    }

    let last = ratios.iter().rposition(|ratio| *ratio > 0.0).unwrap();
    let mut start = 0;
    let mut cumulative = 0.0;
    let cells = &offsets[1..];
    let mut shards = Vec::with_capacity(ratios.len());
    for (device, &ratio) in ratios.iter().enumerate() {
        let end = if ratio == 0.0 {
            start
        } else if device == last {
            cells.len()
        } else {
            cumulative += ratio / total_ratio;
            let rows = cumulative.min(1.0) * total_rows as f64;
            let nearest = rows.round();
            // Ratios produced from integral row counts can land a few ULPs
            // above the integer after normalization.
            let target = if (rows - nearest).abs() <= 8.0 * f64::EPSILON * rows {
                nearest as i64
            } else {
                rows.ceil() as i64
            };
            let containing = cells.partition_point(|&offset| offset < target);
            (containing + 1).min(cells.len()).max(start)
        };
        shards.push(start..end);
        start = end;
    }
    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_whole_cells_and_preserves_empty_shards() -> Result<()> {
        let offsets = [0, 0, 13, 13, 15, 25, 25];
        assert_eq!(
            shard_boundaries(&offsets, &[0.0, 1.0, 1.0, 0.0, 1.0, 0.0])?,
            [0..0, 0..2, 2..5, 5..5, 5..6, 6..6]
        );
        assert_eq!(shard_boundaries(&[0, 0], &[2.0, 5.0])?, [0..0, 0..0]);
        Ok(())
    }

    #[test]
    fn rejects_invalid_weights_and_offsets() {
        for invalid in [
            vec![],
            vec![0.0],
            vec![-0.1, 1.0],
            vec![f64::NAN],
            vec![f64::INFINITY],
        ] {
            assert!(shard_boundaries(&[0, 1], &invalid).is_err());
        }
        for invalid in [vec![], vec![1], vec![0, 2, 1]] {
            assert!(shard_boundaries(&invalid, &[1.0]).is_err());
        }
    }
}
