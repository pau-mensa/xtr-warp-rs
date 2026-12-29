//! Fused range scoring over a CUDA-owned index and query batch.

use super::{query::QueryInput, ranges::RangeShape, CudaIndex, DenseKernel, SelectionOptions};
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
    lut_1bit_nibble: Function,
    d128_1bit: Function,
    d128_2bit: Function,
    d128_4bit: Function,
    generic_2bit: Function,
    generic_4bit: Function,
}

impl RangeScoringKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            lut: module.load_function("xtr_build_query_lut")?,
            lut_1bit_nibble: module.load_function("xtr_build_query_lut_1bit_nibble")?,
            d128_1bit: module.load_function("xtr_score_ranges_1bit_d128")?,
            d128_2bit: module.load_function("xtr_score_ranges_2bit_d128")?,
            d128_4bit: module.load_function("xtr_score_ranges_4bit_d128")?,
            generic_2bit: module.load_function("xtr_score_ranges_2bit_generic")?,
            generic_4bit: module.load_function("xtr_score_ranges_4bit_generic")?,
        })
    }

    fn scorer(&self, nbits: u8, dim: usize) -> &Function {
        match (nbits, dim) {
            (1, 128) => &self.d128_1bit,
            (2, 128) => &self.d128_2bit,
            (4, 128) => &self.d128_4bit,
            (2, _) => &self.generic_2bit,
            (1 | 4, _) => &self.generic_4bit,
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
        ensure!(
            max_rows_per_query > 0,
            "Posting row budget must be positive"
        );
        let shape =
            RangeShape::for_queries(queries.len(), self.metadata.dim, tokens, options.nprobe)?;
        let result = self.runtime.with_posting_ranges(
            &self.centroids,
            &self.sizes,
            self.local_sizes.as_ref().unwrap_or(&self.sizes),
            QueryInput::Host(queries),
            0..queries.len(),
            tokens,
            DenseKernel::Tile32x64,
            options,
            None,
            &shape,
            None,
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
                let offsets = ranges.row_offsets.to_host_vec(stream)?;
                let mse = selected.mse.to_host_vec(stream)?;
                let width = tokens * self.metadata.dim;
                let lut_len = tokens
                    .checked_mul(self.lut_floats_per_token())
                    .context("Query LUT size overflow")?;
                // SAFETY: the LUT kernel writes all values before each scorer uses them.
                let lut = unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, lut_len)? };
                let cells = shape.cells_per_query as usize;
                totals.into_iter().zip(offsets.chunks_exact(cells + 1)).zip(mse.chunks_exact(tokens))
                    .enumerate().map(|(i, ((rows, offsets), mse))| {
                        let mut result = ScoredPostingQuery {
                            cell_offsets: offsets.to_vec(), missing_similarity: mse.to_vec(),
                            ..ScoredPostingQuery::default()
                        };
                        if rows > 0 {
                            let span = i * cells..(i + 1) * cells;
                            let args = [
                                ranges.begins.slice(span.clone())?.cu_deviceptr(),
                                ranges.counts.slice(span.clone())?.cu_deviceptr(),
                                ranges.row_offsets.slice(i * (cells + 1)..(i + 1) * (cells + 1))?.cu_deviceptr(),
                                ranges.tile_ends.slice(span.clone())?.cu_deviceptr(),
                                selected.scores.slice(span)?.cu_deviceptr(),
                            ];
                            self.enqueue_query_lut(queries, &lut, i * width, width, None)?;
                            (result.pids, result.scores) =
                                self.score_one(&lut, args, cells, options.nprobe, usize::try_from(rows)?)?;
                        }
                        Ok(result)
                    }).collect()
            },
        )?;
        Ok(result.unwrap_or_else(|| {
            (0..shape.queries)
                .map(|_| ScoredPostingQuery {
                    cell_offsets: vec![0; shape.cells_per_query as usize + 1],
                    missing_similarity: vec![0.0; tokens],
                    ..ScoredPostingQuery::default()
                })
                .collect()
        }))
    }

    /// Unified GPU LUT layout: 1-bit always uses 16-entry nibble LUTs (4 dims/nibble,
    /// `dim * 4` floats/token), while 2-bit and 4-bit use direct dimension-major LUTs.
    pub(super) fn lut_floats_per_token(&self) -> usize {
        if self.metadata.nbits == 1 {
            (self.metadata.dim / 8) * 32
        } else {
            self.metadata.dim * self.weights.len()
        }
    }

    pub(super) fn enqueue_query_lut(
        &self,
        queries: &DeviceBuffer<f32>,
        lut: &DeviceBuffer<f32>,
        start: usize,
        width: usize,
        cap_scratch: Option<(&DeviceBuffer<f32>, &DeviceBuffer<f32>)>,
    ) -> Result<()> {
        let dim = self.metadata.dim;
        ensure!(width % dim == 0, "Invalid query width for LUT construction");
        let num_tokens = width / dim;
        let query = queries.slice(start..start + width)?;
        let source_ptr =
            if let (Some(w_dev), Some((q_tan, q_alpha))) = (&self.cap_w_device, cap_scratch) {
                self.runtime.query.householder(
                    &self.runtime.compute_stream,
                    query.cu_deviceptr(),
                    w_dev,
                    q_tan,
                    q_alpha,
                    u32::try_from(num_tokens)?,
                    u32::try_from(dim)?,
                    self.cap_sign,
                )?;
                q_tan.cu_deviceptr()
            } else {
                query.cu_deviceptr()
            };
        let len = num_tokens
            .checked_mul(self.lut_floats_per_token())
            .context("Query LUT size overflow")?;
        ensure!(len <= lut.len(), "Query LUT is too small");
        let grid = u32::try_from(len.div_ceil(TILE as usize))?;
        ensure!(
            grid <= self.runtime.context.launch_limits()?.max_grid_dim().0,
            "Query LUT exceeds CUDA grid limits"
        );
        let mut query_ptr = source_ptr;
        let mut weight_ptr = self.weights.cu_deviceptr();
        let mut lut_ptr = lut.cu_deviceptr();
        if self.metadata.nbits == 1 {
            let mut tokens_u32 = u32::try_from(num_tokens)?;
            let mut dim_u32 = u32::try_from(dim)?;
            let mut args = [
                arg(&mut query_ptr),
                arg(&mut weight_ptr),
                arg(&mut lut_ptr),
                arg(&mut tokens_u32),
                arg(&mut dim_u32),
            ];
            // SAFETY: the query slice and weight table cover the 1-bit nibble LUT layout,
            // and all buffers belong to the same context and stream.
            unsafe {
                launch_kernel_on_stream(
                    &self.runtime.range_scoring.lut_1bit_nibble,
                    (grid, 1, 1),
                    (TILE, 1, 1),
                    0,
                    &self.runtime.compute_stream,
                    &mut args,
                )
            }
            .context("Building native CUDA 1-bit nibble query LUT")
        } else {
            let mut lut_len = u64::try_from(len)?;
            let mut nbits = u32::from(self.metadata.nbits);
            let mut args = [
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
                    &self.runtime.range_scoring.lut,
                    (grid, 1, 1),
                    (TILE, 1, 1),
                    0,
                    &self.runtime.compute_stream,
                    &mut args,
                )
            }
            .context("Building native CUDA query LUT")
        }
    }

    fn score_one(
        &self,
        lut: &DeviceBuffer<f32>,
        ranges: [u64; 5],
        cells: usize,
        nprobe: usize,
        rows: usize,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let stream = &self.runtime.compute_stream;
        let tiles = u32::try_from(
            rows.div_ceil(TILE as usize)
                .checked_add(cells)
                .context("Posting grid overflow")?,
        )?;
        let grid_limit = self.runtime.context.launch_limits()?.max_grid_dim().0;
        ensure!(
            tiles <= grid_limit,
            "Packed scoring exceeds CUDA grid limits"
        );
        let function = self
            .runtime
            .range_scoring
            .scorer(self.metadata.nbits, self.metadata.dim);

        // SAFETY: every row in the scanned range is written once by the
        // scorer before the destination is read on this stream.
        let pids = unsafe { DeviceBuffer::<i64>::uninitialized_async(stream, rows)? };
        let scores = unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, rows)? };
        let result = (|| {
            let [begins, counts, offsets, tile_ends, centroid_scores] = ranges;
            let mut pointers = [
                self.residuals.cu_deviceptr(),
                self.pids.cu_deviceptr(),
                lut.cu_deviceptr(),
                begins,
                counts,
                offsets,
                tile_ends,
                centroid_scores,
                0, // Token IDs are implicit in the token-major cell order.
                scores.cu_deviceptr(),
                pids.cu_deviceptr(),
            ];
            let mut args: Vec<*mut c_void> = pointers.iter_mut().map(arg).collect();
            let mut num_cells = u32::try_from(cells)?;
            let mut nprobe = u32::try_from(nprobe)?;
            let mut packed_dim =
                u32::try_from(self.metadata.dim / (8 / self.metadata.nbits as usize))?;
            args.extend([arg(&mut num_cells), arg(&mut nprobe), arg(&mut packed_dim)]);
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
        backend::{
            cpu::{residual::PackedResidualScorer, search::finish_ranked},
            cuda::CudaRuntime,
        },
        storage::metadata::IndexMetadata,
    };
    use std::collections::{HashMap, HashSet};

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn scores_owned_postings_in_query_and_cell_order() -> Result<()> {
        for (nbits, dim) in [
            (1, 16),
            (2, 12),
            (4, 12), // Non-word strides
            (1, 96),
            (2, 96),
            (4, 96),
            (1, 128),
            (2, 128),
            (4, 128),
            (1, 160),
            (2, 160),
            (4, 160), // LUTs larger than the shared buffer
        ] {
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
            let pids: Vec<i64> = (0..258).collect();
            let pid_bytes: Vec<_> = pids
                .iter()
                .flat_map(|&id| (id as i32).to_le_bytes())
                .collect();

            let centroids = runtime.upload_centroids(&centers, dim)?;
            let sizes = runtime.upload_posting_sizes(&counts)?;
            let stream = &runtime.compute_stream;
            let mut index = CudaIndex {
                document_ids: super::super::index::DocumentIds::Dense(258),
                documents: super::super::index::DeviceDocumentIds {
                    count: 258,
                    sparse: None,
                },
                centroids,
                sizes,
                local_sizes: None,
                local_cell_sizes: counts.to_vec(),
                pids: DeviceBuffer::from_host(stream, &pid_bytes)?,
                residuals: DeviceBuffer::from_host(stream, &packed)?,
                cap_scales: None,
                cap_w_device: None,
                cap_sign: 1.0,
                centroid_alphas: None,
                weights: DeviceBuffer::from_host(stream, &weights)?,
                deleted: Default::default(),
                pole_u1: vec![0.0; dim],
                #[cfg(feature = "native-python")]
                pole_device: DeviceBuffer::from_host(stream, &vec![0.0f32; dim])?,
                doc_mean_norm: 0.0,
                posting_map: std::sync::Mutex::new(None),
                runtime,
                metadata: IndexMetadata {
                    version: Some(crate::storage::metadata::LIBRARY_VERSION.to_owned()),
                    num_chunks: 0,
                    nbits: nbits as u8,
                    num_partitions: 3,
                    num_embeddings: 258,
                    avg_doclen: 1.0,
                    num_passages: 258,
                    next_passage_id: 258,
                    num_centroids: 3,
                    dim,
                    created_at: String::new(),
                    doc_mean_norm: 0.0,
                    angular_kmeans: false,
                    polar_prune: false,
                    cap_codec: None,
                },
            };
            let mut queries = vec![0.0; 3 * tokens * dim];
            queries[0] = 1.0;
            queries[2 * dim + 1] = 1.0;
            queries[2 * tokens * dim + 1] = 1.0;
            for row in queries
                .chunks_exact_mut(dim)
                .filter(|q| q[0] != 0.0 || q[1] != 0.0)
            {
                for (d, value) in row[3..].iter_mut().enumerate() {
                    *value = (d as f32 * 0.17).cos();
                }
            }

            let options = SelectionOptions {
                bound: 3,
                nprobe,
                t_prime: 5,
                threshold: 0.4,
            };
            let result = index.score_queries(&queries, tokens, options, 516)?;
            let search = |max_rows_per_query| {
                index.search(
                    &queries,
                    3,
                    tokens,
                    &crate::backend::cuda::CudaSearchOptions {
                        selection: options,
                        max_rows_per_query,
                        ..Default::default()
                    },
                    None,
                )
            };
            let expected = search(516)?;
            for budget in [129, 256, 257, 258, 515] {
                assert_eq!(search(budget)?, expected, "window budget {budget}");
            }
            index.update_tombstones(&[pids[3]]);
            let subsets = vec![
                vec![pids[7], pids[3], pids[2], pids[2]],
                vec![],
                pids.clone(),
            ];
            let ranked_search = |cuda_workspace_bytes| {
                index.search(
                    &queries,
                    3,
                    tokens,
                    &crate::backend::cuda::CudaSearchOptions {
                        selection: options,
                        k: 3,
                        max_candidates: 4,
                        max_rows_per_query: 1,
                        cuda_workspace_bytes,
                        ..Default::default()
                    },
                    Some(&subsets),
                )
            };
            let ranked = ranked_search(None)?;
            let budget = (index.lut_floats_per_token() + dim) * 4 + 600;
            let partitioned = ranked_search(Some(budget))?;
            assert_eq!(partitioned, ranked);
            for ((query, actual), subset) in result.iter().zip(&ranked).zip(subsets) {
                let subset = subset.into_iter().collect::<HashSet<_>>();
                let mut deltas = HashMap::<i64, f32>::new();
                for (token, &mse) in query.missing_similarity.iter().enumerate() {
                    let mut maxima = HashMap::<i64, f32>::new();
                    let range = query.cell_offsets[token * nprobe] as usize
                        ..query.cell_offsets[(token + 1) * nprobe] as usize;
                    for (&pid, &score) in query.pids[range.clone()].iter().zip(&query.scores[range])
                    {
                        if subset.contains(&pid) {
                            let delta = (score - mse).max(0.0);
                            maxima
                                .entry(pid)
                                .and_modify(|max| *max = max.max(delta))
                                .or_insert(delta);
                        }
                    }
                    for (pid, delta) in maxima {
                        *deltas.entry(pid).or_default() += delta;
                    }
                }
                let baseline = query.missing_similarity.iter().sum::<f32>();
                assert_eq!(
                    *actual,
                    finish_ranked(
                        deltas
                            .into_iter()
                            .map(|(pid, delta)| (pid, baseline + delta)),
                        3,
                        4,
                        &index.deleted
                    ),
                );
            }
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
                assert_eq!(actual.scores.len(), expected_scores.len());
                for (a, b) in actual.scores.iter().zip(&expected_scores) {
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "nbits={nbits} dim={dim} score mismatch: {a} vs {b}"
                    );
                }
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
