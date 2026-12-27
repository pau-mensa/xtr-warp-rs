//! Bounded CPU assignment to a frozen FP16 centroid table.

use super::dense::{CentroidLayout, CentroidTable, QUERY_TILE};
use anyhow::{ensure, Context, Result};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};

pub struct CpuCentroidAssigner {
    centroids: CentroidTable,
    centroid_count: usize,
    dim: usize,
    workers: ThreadPool,
}

impl CpuCentroidAssigner {
    pub fn new(dim: usize, centroids: &[f16], threads: usize) -> Result<Self> {
        ensure!(
            dim > 0 && !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid assignment centroid layout"
        );
        ensure!(threads > 0, "Assignment thread count must be positive");
        let centroid_count = centroids.len() / dim;
        ensure!(i64::try_from(centroid_count).is_ok(), "Too many centroids");
        let centroids = CentroidTable::new(
            centroids.iter().map(|value| value.to_f32()).collect(),
            dim,
            CentroidLayout::Panels,
        )?;
        let workers = ThreadPoolBuilder::new().num_threads(threads).build()?;
        Ok(Self {
            centroids,
            centroid_count,
            dim,
            workers,
        })
    }

    pub fn assign(&self, embeddings: &[f16]) -> Result<Vec<i64>> {
        ensure!(
            embeddings.len() % self.dim == 0,
            "Invalid assignment embedding layout"
        );
        if embeddings.is_empty() {
            return Ok(Vec::new());
        }

        let rows = embeddings.len() / self.dim;
        let mut assignments = vec![0; rows];
        let workers = self.workers.current_num_threads();
        let tile_elements = self
            .dim
            .checked_mul(QUERY_TILE)
            .context("Assignment tile size overflow")?;
        let block_rows = rows.div_ceil(workers);
        let block_elements = block_rows
            .checked_mul(self.dim)
            .context("Assignment block size overflow")?;
        self.workers.install(|| {
            embeddings
                .par_chunks(block_elements)
                .zip(assignments.par_chunks_mut(block_rows))
                .for_each(|(embeddings, assignments)| {
                    let mut queries = Vec::new();
                    let mut scores = Vec::new();
                    let mut rounded = Vec::new();
                    for (tile, codes) in embeddings
                        .chunks(tile_elements)
                        .zip(assignments.chunks_mut(QUERY_TILE))
                    {
                        queries.clear();
                        queries.extend(tile.iter().map(|value| value.to_f32()));
                        self.centroids.score_tile(&queries, &mut scores);
                        rounded.resize(scores.len(), f16::ZERO);
                        // The saved codec takes argmax after converting the accumulated
                        // dot to half. Values that tie there keep the first ID.
                        rounded.convert_from_f32_slice(&scores);
                        for (row, code) in rounded.chunks_exact(self.centroids.stride()).zip(codes)
                        {
                            *code = first_max(&row[..self.centroid_count]) as i64;
                        }
                    }
                });
        });
        Ok(assignments)
    }
}

fn first_max(values: &[f16]) -> usize {
    let mut best = values[0];
    let mut best_index = 0;
    for (index, &value) in values.iter().enumerate().skip(1) {
        if value > best || (value.is_nan() && !best.is_nan()) {
            best = value;
            best_index = index;
        }
    }
    best_index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_rounds_before_ties_and_ignores_padding() -> Result<()> {
        let dim = 3;
        let c = [
            1.0,
            0.0001220703125,
            -2.0,
            1.0,
            0.000244140625,
            -2.0,
            1.5,
            0.0,
            -5.0,
        ];
        let centroids: Vec<_> = c.into_iter().map(f16::from_f32).collect();
        let queries = [
            1.0, 1.0, 1.0, // all negative; first is tied with second in half
            1.0, 0.0, 0.0, // third
            0.0, 1.0, 0.0, // second
            0.0, 0.0, 0.0, // all tied
            0.0, 0.0, -1.0, // third
        ];
        let queries: Vec<_> = queries.into_iter().map(f16::from_f32).collect();
        let assigner = CpuCentroidAssigner::new(dim, &centroids, 2)?;
        assert_eq!(assigner.assign(&queries)?, [0, 2, 1, 0, 2]);
        assert!(assigner.assign(&[] as &[f16])?.is_empty());
        assert!(assigner.assign(&queries[..2]).is_err());
        assert!(CpuCentroidAssigner::new(0, &centroids, 1).is_err());
        assert!(CpuCentroidAssigner::new(dim, &[], 1).is_err());
        assert!(CpuCentroidAssigner::new(dim, &centroids, 0).is_err());
        Ok(())
    }

    #[test]
    fn assignment_selects_the_first_nan() -> Result<()> {
        let centroids = [f16::ZERO, f16::NAN, f16::NAN];
        let assigner = CpuCentroidAssigner::new(1, &centroids, 1)?;
        assert_eq!(assigner.assign(&[f16::ONE])?, [1]);
        Ok(())
    }
}
