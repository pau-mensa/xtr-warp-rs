//! CPU centroid dots over contiguous rows or prepared centroid panels.

use anyhow::{ensure, Context, Result};

const PANEL_COLUMNS: usize = 64;
pub(super) const QUERY_TILE: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CentroidLayout {
    #[default]
    Rows,
    Panels,
}

pub(super) struct CentroidTable {
    values: Vec<f32>,
    dim: usize,
    stride: usize,
    layout: CentroidLayout,
}

impl CentroidTable {
    pub(super) fn new(values: Vec<f32>, dim: usize, layout: CentroidLayout) -> Result<Self> {
        ensure!(
            dim > 0 && values.len() % dim == 0,
            "Invalid centroid layout"
        );
        let count = values.len() / dim;
        if layout == CentroidLayout::Rows {
            return Ok(Self {
                values,
                dim,
                stride: count,
                layout,
            });
        }
        let panels = count.div_ceil(PANEL_COLUMNS);
        let stride = panels
            .checked_mul(PANEL_COLUMNS)
            .context("Centroid panel overflow")?;
        let mut packed = vec![
            0.0;
            stride
                .checked_mul(dim)
                .context("Centroid panel size overflow")?
        ];
        for (id, row) in values.chunks_exact(dim).enumerate() {
            let panel = id / PANEL_COLUMNS;
            let lane = id % PANEL_COLUMNS;
            for (d, &value) in row.iter().enumerate() {
                packed[(panel * dim + d) * PANEL_COLUMNS + lane] = value;
            }
        }
        // Only the chosen layout stays resident after load.
        Ok(Self {
            values: packed,
            dim,
            stride,
            layout,
        })
    }

    pub(super) fn stride(&self) -> usize {
        self.stride
    }

    pub(super) fn copy_centroid(&self, cell: usize, dst: &mut [f32]) {
        debug_assert_eq!(dst.len(), self.dim);
        if self.layout == CentroidLayout::Rows {
            dst.copy_from_slice(&self.values[cell * self.dim..(cell + 1) * self.dim]);
        } else {
            let panel = cell / PANEL_COLUMNS;
            let lane = cell % PANEL_COLUMNS;
            for (d, slot) in dst.iter_mut().enumerate() {
                *slot = self.values[(panel * self.dim + d) * PANEL_COLUMNS + lane];
            }
        }
    }

    /// Score up to QUERY_TILE rows into a row-major buffer. In panel mode
    /// each result row is padded to the panel width. Selection slices the
    /// actual centroid count before considering any score.
    pub(super) fn score_tile(&self, queries: &[f32], scores: &mut Vec<f32>) {
        scores.clear();
        let rows = queries.len() / self.dim;
        if rows == 0 || self.stride == 0 {
            return;
        }
        if self.layout == CentroidLayout::Rows {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                scores.resize(rows * self.stride, 0.0);
                // SAFETY: CPU features checked above, each input row has
                // self.dim elements and each result row has stride elements.
                unsafe {
                    match rows {
                        1 => x86::row_dots::<1>(queries, &self.values, self.dim, scores),
                        2 => x86::row_dots::<2>(queries, &self.values, self.dim, scores),
                        3 => x86::row_dots::<3>(queries, &self.values, self.dim, scores),
                        4 => x86::row_dots::<4>(queries, &self.values, self.dim, scores),
                        _ => unreachable!("Validated query tile width"),
                    }
                }
                return;
            }
            for query in queries.chunks_exact(self.dim) {
                scores.extend(
                    self.values
                        .chunks_exact(self.dim)
                        .map(|row| scalar(query, row)),
                );
            }
            return;
        }
        scores.resize(rows * self.stride, 0.0);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: the CPU supports AVX-512F. Both panel and output rows
            // are multiples of 64, and queries contain exactly rows*dim values.
            unsafe {
                match rows {
                    1 => x86::panel_dots::<1>(queries, &self.values, self.dim, scores),
                    2 => x86::panel_dots::<2>(queries, &self.values, self.dim, scores),
                    3 => x86::panel_dots::<3>(queries, &self.values, self.dim, scores),
                    4 => x86::panel_dots::<4>(queries, &self.values, self.dim, scores),
                    _ => unreachable!("Validated query tile width"),
                }
            }
            return;
        }
        // Portable fallback for explicit panel layout on other processors.
        for (query, output) in queries
            .chunks_exact(self.dim)
            .zip(scores.chunks_exact_mut(self.stride))
        {
            for (panel, result) in self
                .values
                .chunks_exact(self.dim * PANEL_COLUMNS)
                .zip(output.chunks_exact_mut(PANEL_COLUMNS))
            {
                for (&q, weights) in query.iter().zip(panel.chunks_exact(PANEL_COLUMNS)) {
                    for (score, &weight) in result.iter_mut().zip(weights) {
                        *score = q.mul_add(weight, *score);
                    }
                }
            }
        }
    }
}

fn scalar(query: &[f32], row: &[f32]) -> f32 {
    query.iter().zip(row).map(|(&q, &c)| q * c).sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn row_dots<const ROWS: usize>(
        queries: &[f32],
        centroids: &[f32],
        dim: usize,
        scores: &mut [f32],
    ) {
        let vector_end = dim / 8 * 8;
        let stride = centroids.len() / dim;
        for (cell, row) in centroids.chunks_exact(dim).enumerate() {
            // Load each centroid once for all query rows, preserving the
            // eight independent accumulators and reduction order per dot.
            let mut accum = [_mm256_setzero_ps(); ROWS];
            for offset in (0..vector_end).step_by(8) {
                let c = _mm256_loadu_ps(row.as_ptr().add(offset));
                for r in 0..ROWS {
                    let q = _mm256_loadu_ps(queries.as_ptr().add(r * dim + offset));
                    accum[r] = _mm256_fmadd_ps(q, c, accum[r]);
                }
            }
            for r in 0..ROWS {
                let mut lanes = [0.0; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), accum[r]);
                let tail = &queries[r * dim + vector_end..(r + 1) * dim];
                scores[r * stride + cell] =
                    lanes.into_iter().sum::<f32>() + super::scalar(tail, &row[vector_end..]);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn panel_dots<const ROWS: usize>(
        queries: &[f32],
        panels: &[f32],
        dim: usize,
        scores: &mut [f32],
    ) {
        const COLS: usize = super::PANEL_COLUMNS;
        const LANES: usize = 16;
        let stride = panels.len() / dim;
        for (panel_idx, panel) in panels.chunks_exact(dim * COLS).enumerate() {
            let mut accum = [[_mm512_setzero_ps(); COLS / LANES]; ROWS];
            for d in 0..dim {
                // One 64-centroid vector panel is reused across query rows.
                let weights = std::array::from_fn::<_, { COLS / LANES }, _>(|v| {
                    _mm512_loadu_ps(panel.as_ptr().add(d * COLS + v * LANES))
                });
                for row in 0..ROWS {
                    let q = _mm512_set1_ps(*queries.get_unchecked(row * dim + d));
                    for v in 0..COLS / LANES {
                        accum[row][v] = _mm512_fmadd_ps(q, weights[v], accum[row][v]);
                    }
                }
            }
            for row in 0..ROWS {
                for v in 0..COLS / LANES {
                    _mm512_storeu_ps(
                        scores
                            .as_mut_ptr()
                            .add(row * stride + panel_idx * COLS + v * LANES),
                        accum[row][v],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_centroid_scores_match_scalar_for_partial_vectors() {
        for dim in [4, 12, 96, 128, 132] {
            let queries: Vec<_> = (0..dim * QUERY_TILE)
                .map(|d| (d as f32 * 0.3).sin())
                .collect();
            let c: Vec<_> = (0..dim * 65).map(|d| (d as f32 * 0.1).cos()).collect();
            let table = CentroidTable::new(c.clone(), dim, CentroidLayout::Rows).unwrap();
            let mut scores = Vec::new();
            let mut single = Vec::new();
            for rows in 1..=QUERY_TILE {
                table.score_tile(&queries[..rows * dim], &mut scores);
                assert_eq!(scores.len(), rows * 65);
                for (q, output) in queries.chunks_exact(dim).zip(scores.chunks_exact(65)) {
                    table.score_tile(q, &mut single);
                    assert_eq!(output, single);
                    for (row, &score) in c.chunks_exact(dim).zip(output) {
                        assert!((scalar(q, row) - score).abs() < 2e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn panel_tiles_match_fp32_fma_with_odd_centroid_counts() -> Result<()> {
        for dim in [12, 96, 128] {
            for count in [1, 63, 64, 65, 129] {
                let centroids: Vec<_> = (0..dim * count)
                    .map(|d| -(1.0 + (d as f32 * 0.1).cos()))
                    .collect();
                let table = CentroidTable::new(centroids.clone(), dim, CentroidLayout::Panels)?;
                for rows in 1..=QUERY_TILE {
                    let queries: Vec<_> = (0..rows * dim)
                        .map(|d| 0.1 + (d as f32 * 0.125).sin().abs())
                        .collect();
                    let mut scores = Vec::new();
                    table.score_tile(&queries, &mut scores);
                    for (q, output) in queries
                        .chunks_exact(dim)
                        .zip(scores.chunks_exact(table.stride()))
                    {
                        for (c, &score) in centroids.chunks_exact(dim).zip(output) {
                            let expected = q
                                .iter()
                                .zip(c)
                                .fold(0.0f32, |acc, (&q, &c)| q.mul_add(c, acc));
                            assert_eq!(expected, score);
                            assert!(score < 0.0);
                        }
                        assert!(output[count..].iter().all(|&score| score == 0.0));
                    }
                }
            }
        }
        Ok(())
    }
}
