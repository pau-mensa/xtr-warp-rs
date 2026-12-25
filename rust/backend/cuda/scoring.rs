//! Fused range scoring over a CUDA-owned index and query batch.

use super::{
    ranges::{DevicePostingRanges, RangeShape},
    selector::DeviceSelection,
    CudaIndex, DenseKernel, SelectionOptions,
};
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, Function, Module};
use std::ffi::c_void;
use std::sync::Arc;

const TILE: u32 = 256;

/// Token-major candidates for one query. Duplicate PIDs are retained for
/// document reduction. Empty cells share adjacent offsets.
#[derive(Debug, Default, PartialEq)]
pub struct ScoredPostingQuery {
    pub pids: Vec<i64>,
    pub scores: Vec<f32>,
    pub cell_offsets: Vec<i64>,
    pub missing_similarity: Vec<f32>,
}

pub(super) struct RangeScoringKernels {
    lut: Function,
    d128_2bit: Function,
    d128_4bit: Function,
    generic_2bit: Function,
    generic_4bit: Function,
}

impl RangeScoringKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            lut: module.load_function("xtr_build_query_lut")?,
            d128_2bit: module.load_function("xtr_score_ranges_2bit_d128")?,
            d128_4bit: module.load_function("xtr_score_ranges_4bit_d128")?,
            generic_2bit: module.load_function("xtr_score_ranges_2bit_generic")?,
            generic_4bit: module.load_function("xtr_score_ranges_4bit_generic")?,
        })
    }

    fn scorer(&self, nbits: u8, dim: usize) -> &Function {
        match (nbits, dim) {
            (2, 128) => &self.d128_2bit,
            (4, 128) => &self.d128_4bit,
            (2, _) => &self.generic_2bit,
            (4, _) => &self.generic_4bit,
            _ => unreachable!("Validated residual width"),
        }
    }
}

impl CudaIndex {
    /// Prepare a padded batch and score its posting ranges on the index
    /// device. Candidate counts are read once for the batch. This diagnostic
    /// API exposes candidate scores before document reduction.
    pub fn score_queries(
        &self,
        queries: &[f32],
        tokens: usize,
        options: SelectionOptions,
        max_rows_per_query: usize,
    ) -> Result<Vec<ScoredPostingQuery>> {
        let mut results = Vec::new();
        self.visit_scored_queries(queries, tokens, options, max_rows_per_query, |result| {
            results.push(result)
        })?;
        Ok(results)
    }

    pub(super) fn visit_scored_queries(
        &self,
        queries: &[f32],
        tokens: usize,
        options: SelectionOptions,
        max_rows_per_query: usize,
        mut visit: impl FnMut(ScoredPostingQuery),
    ) -> Result<()> {
        ensure!(
            max_rows_per_query > 0,
            "Posting row budget must be positive"
        );
        let shape = RangeShape::for_queries(queries, self.metadata.dim, tokens, options.nprobe)?;
        let result = self.runtime.with_posting_ranges(
            &self.centroids, &self.sizes, self.local_sizes.as_ref().unwrap_or(&self.sizes), queries, tokens,
            DenseKernel::Tile32x64, options, &shape,
            |_, queries, selected, ranges| {
                let stream = &self.runtime.compute_stream;
                let totals = ranges.totals.to_host_vec(stream)?;
                let budget = i64::try_from(max_rows_per_query).unwrap_or(i64::MAX);
                for (i, &total) in totals.iter().enumerate() {
                    ensure!(
                        (0..=budget).contains(&total),
                        "Query {i} requires {total} posting rows, exceeding the {max_rows_per_query}-row budget",
                    );
                }
                // The diagnostic result includes the descriptors needed for
                // a reference reducer. Scoring consumes their GPU buffers.
                let offsets = ranges.row_offsets.to_host_vec(stream)?;
                let mse = selected.mse.to_host_vec(stream)?;
                let lut_len = tokens.checked_mul(self.metadata.dim)
                    .and_then(|n| n.checked_mul(self.weights.len())).context("Query LUT size overflow")?;
                // SAFETY: the LUT kernel writes all values for each query
                // before the same-stream scorer starts using them.
                let lut = unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, lut_len)? };
                let calls: Result<()> = totals.into_iter().zip(offsets.chunks_exact(shape.cells_per_query as usize + 1))
                    .zip(mse.chunks_exact(tokens)).enumerate().try_for_each(|(i, ((rows, offsets), mse))| {
                        let (pids, scores) = if rows == 0 {
                            (Vec::new(), Vec::new())
                        } else {
                            self.score_one(queries, selected, ranges, &lut, tokens, options.nprobe, i, usize::try_from(rows)?)?
                        };
                        visit(ScoredPostingQuery {
                            pids, scores, cell_offsets: offsets.to_vec(), missing_similarity: mse.to_vec(),
                        });
                        Ok(())
                    });
                if calls.is_err() && stream.synchronize().is_err() {
                    std::mem::forget((
                        lut, self.weights.storage().clone(),
                        self.runtime.range_scoring.lut.clone(), stream.clone(),
                    ));
                }
                calls
            },
        )?;
        if result.is_none() {
            for _ in 0..shape.queries {
                visit(ScoredPostingQuery {
                    cell_offsets: vec![0; shape.cells_per_query as usize + 1],
                    missing_similarity: vec![0.0; tokens],
                    ..ScoredPostingQuery::default()
                });
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_one(
        &self,
        queries: &DeviceBuffer<f32>,
        selected: &DeviceSelection,
        ranges: &DevicePostingRanges,
        lut: &DeviceBuffer<f32>,
        tokens: usize,
        nprobe: usize,
        query: usize,
        rows: usize,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let stream = &self.runtime.compute_stream;
        let cells = tokens * nprobe;
        let first = query * cells;
        let offsets = query * (cells + 1);
        let query_width = tokens * self.metadata.dim;
        let query_start = query * query_width;
        let lut_grid = u32::try_from(lut.len().div_ceil(TILE as usize))?;
        let tiles = u32::try_from(
            rows.div_ceil(TILE as usize)
                .checked_add(cells)
                .context("Posting grid overflow")?,
        )?;
        let grid_limit = self.runtime.context.launch_limits()?.max_grid_dim().0;
        ensure!(
            lut_grid <= grid_limit && tiles <= grid_limit,
            "Packed scoring exceeds CUDA grid limits"
        );
        let kernels = &self.runtime.range_scoring;
        let function = kernels.scorer(self.metadata.nbits, self.metadata.dim);

        // SAFETY: every row in the scanned range is written once by the
        // scorer before the destination is read on this stream.
        let pids = unsafe { DeviceBuffer::<i64>::uninitialized_async(stream, rows)? };
        let scores = unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, rows)? };
        let result = (|| {
            let query = queries.slice(query_start..query_start + query_width)?;
            let mut query_ptr = query.cu_deviceptr();
            let mut weight_ptr = self.weights.cu_deviceptr();
            let mut lut_ptr = lut.cu_deviceptr();
            let mut lut_len = u64::try_from(lut.len())?;
            let mut nbits = u32::from(self.metadata.nbits);
            let mut lut_args = [
                arg(&mut query_ptr),
                arg(&mut weight_ptr),
                arg(&mut lut_ptr),
                arg(&mut lut_len),
                arg(&mut nbits),
            ];
            // SAFETY: the query slice and weight table cover the LUT layout,
            // and all buffers belong to the same context and stream.
            unsafe {
                launch_kernel_on_stream(
                    &kernels.lut,
                    (lut_grid, 1, 1),
                    (TILE, 1, 1),
                    0,
                    stream,
                    &mut lut_args,
                )
            }
            .context("Building native CUDA query LUT")?;
            let mut pointers = [
                self.residuals.cu_deviceptr(),
                self.pids.cu_deviceptr(),
                lut.cu_deviceptr(),
                ranges.begins.slice(first..first + cells)?.cu_deviceptr(),
                ranges.counts.slice(first..first + cells)?.cu_deviceptr(),
                ranges
                    .row_offsets
                    .slice(offsets..offsets + cells + 1)?
                    .cu_deviceptr(),
                ranges.tile_ends.slice(first..first + cells)?.cu_deviceptr(),
                selected.scores.slice(first..first + cells)?.cu_deviceptr(),
                0, // Token IDs are implicit in the token-major cell order.
                scores.cu_deviceptr(),
                pids.cu_deviceptr(),
            ];
            let mut args: Vec<*mut c_void> = pointers.iter_mut().map(arg).collect();
            let mut num_cells = u32::try_from(cells)?;
            let mut nprobe = u32::try_from(nprobe)?;
            let mut packed_dim =
                u32::try_from(self.metadata.dim / (8 / self.metadata.nbits as usize))?;
            let mut pid_width = self.pid_width;
            args.extend([
                arg(&mut num_cells),
                arg(&mut nprobe),
                arg(&mut packed_dim),
                arg(&mut pid_width),
            ]);
            // SAFETY: ranges cover validated posting lists and disjoint
            // output segments. The kernel skips excess tiles before reading.
            unsafe {
                launch_kernel_on_stream(function, (tiles, 1, 1), (TILE, 1, 1), 0, stream, &mut args)
            }
            .context("Scoring native CUDA posting ranges")?;
            Ok((pids.to_host_vec(stream)?, scores.to_host_vec(stream)?))
        })();
        if result.is_err() && stream.synchronize().is_err() {
            std::mem::forget((
                pids,
                scores,
                self.pids.storage().clone(),
                self.residuals.storage().clone(),
                function.clone(),
                stream.clone(),
            ));
        }
        result
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        backend::{cpu::residual::PackedResidualScorer, cuda::CudaRuntime},
        storage::metadata::IndexMetadata,
    };

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn scores_owned_postings_in_query_and_cell_order() -> Result<()> {
        for (nbits, dim, pid_width) in [(2, 96, 4), (4, 96, 8), (2, 128, 8), (4, 128, 4)] {
            let mut runtime = CudaRuntime::new(0)?;
            let nprobe = 3;
            let tokens = 3;
            let mut centers = vec![0.0; nprobe * dim];
            centers[0] = 1.0;
            centers[dim + 1] = 1.0;
            centers[2 * dim + 2] = 1.0;
            let counts = [257, 1, 0];
            let widths = dim / (8 / nbits);
            let weights: Vec<f32> = (0..1 << nbits).map(|i| (i as f32 - 3.0) / 16.0).collect();
            let packed: Vec<u8> = (0..258 * widths).map(|i| (i * 13 + 19) as u8).collect();
            let pids: Vec<i64> = (0..258)
                .map(|i| if pid_width == 4 { i } else { (1 << 40) + i })
                .collect();
            let pid_bytes: Vec<_> = pids
                .iter()
                .flat_map(|&id| id.to_le_bytes().into_iter().take(pid_width))
                .collect();

            let centroids = runtime.upload_centroids(&centers, dim)?;
            let sizes = runtime.upload_posting_sizes(&counts)?;
            let stream = &runtime.compute_stream;
            let index = CudaIndex {
                centroids,
                sizes,
                pids: DeviceBuffer::from_host(stream, &pid_bytes)?,
                residuals: DeviceBuffer::from_host(stream, &packed)?,
                weights: DeviceBuffer::from_host(stream, &weights)?,
                deleted: Default::default(),
                pid_width: pid_width as u32,
                runtime,
                metadata: IndexMetadata {
                    num_chunks: 0,
                    nbits: nbits as u8,
                    num_partitions: 3,
                    num_embeddings: 258,
                    avg_doclen: 1.0,
                    num_passages: 258,
                    next_passage_id: (1 << 41),
                    num_centroids: 3,
                    dim,
                    created_at: String::new(),
                },
            };
            let mut queries = vec![0.0; 3 * tokens * dim];
            queries[0] = 1.0;
            queries[2 * dim + 1] = 1.0;
            queries[2 * tokens * dim + 1] = 1.0;

            let options = SelectionOptions {
                bound: 3,
                nprobe,
                t_prime: 5,
                threshold: 0.4,
            };
            let result = index.score_queries(&queries, tokens, options, 516)?;
            assert_eq!(result.len(), 3);
            assert!(result[1].pids.is_empty());
            for (query, expected) in [
                (
                    0,
                    [(0, 0..257), (0, 257..258), (2, 257..258), (2, 0..257)].as_slice(),
                ),
                (2, [(0, 257..258), (0, 0..257)].as_slice()),
            ] {
                let actual = &result[query];
                let mut expected_pids = Vec::new();
                let mut expected_scores = Vec::new();
                for (i, (token, rows)) in expected.iter().enumerate() {
                    let start = (query * tokens + token) * dim;
                    let scorer = PackedResidualScorer::new(
                        &queries[start..start + dim],
                        &weights,
                        nbits as u8,
                    )?;
                    let center_score = if i % 2 == 0 { 1.0 } else { 0.0 };
                    for row in rows.clone() {
                        expected_pids.push(pids[row]);
                        expected_scores.push(
                            scorer
                                .score(&packed[row * widths..(row + 1) * widths], center_score)?,
                        );
                    }
                }
                assert_eq!(actual.pids, expected_pids);
                assert_eq!(actual.scores, expected_scores);
            }
            assert_eq!(
                result[0].cell_offsets,
                [0, 257, 258, 258, 258, 258, 258, 259, 516, 516]
            );
            assert_eq!(result[0].missing_similarity, [1.0, 0.0, 0.0]);
            assert!(index
                .score_queries(&queries, tokens, options, 515)
                .unwrap_err()
                .to_string()
                .contains("requires 516 posting rows"));
        }
        Ok(())
    }
}
