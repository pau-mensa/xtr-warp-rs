//! Temporary device-side assembly for the native CUDA merger. Each shard
//! retains its own cell order, with an explicit global token per cell.

use super::*;
use crate::utils::cuda_stream::CudaStream;
use anyhow::{ensure, Context};

struct DeviceRows {
    sizes: Tensor,
    pids: Tensor,
    scores: Tensor,
}

struct MappedRows {
    sizes: ReadOnlyTensor,
    pids: ReadOnlyTensor,
    scores: ReadOnlyTensor,
    tokens: ReadOnlyTensor,
}

/// Upload one CPU shard's wave in three bulk transfers. Keep per-query
/// slices in shard-local cell order until final merging.
fn upload_cpu_shard(
    outputs: Vec<(usize, ShardOut)>,
    device: Device,
) -> Result<Vec<(usize, DeviceRows)>> {
    let mut sizes = Vec::<i32>::new();
    let mut pids = Vec::<i64>::new();
    let mut scores = Vec::<f32>::new();
    let mut spans = Vec::with_capacity(outputs.len());
    for (b, out) in outputs {
        ensure!(
            out.passage_ids.len() == out.scores.len(),
            "CPU candidate score count mismatch"
        );
        let sum = out.sizes.iter().try_fold(0usize, |total, &count| {
            total
                .checked_add(usize::try_from(count)?)
                .context("CPU candidate count overflow")
        })?;
        ensure!(
            sum == out.passage_ids.len(),
            "CPU cell counts do not match emitted records"
        );
        if sum == 0 {
            continue;
        }
        let cell_start = sizes.len();
        let cand_start = pids.len();
        sizes.extend(out.sizes);
        pids.extend(out.passage_ids);
        scores.extend(out.scores);
        spans.push((b, cell_start, sizes.len(), cand_start, pids.len()));
    }
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let sizes = Tensor::f_from_slice(&sizes)?.f_to_device(device)?;
    let pids = Tensor::f_from_slice(&pids)?.f_to_device(device)?;
    let scores = Tensor::f_from_slice(&scores)?.f_to_device(device)?;
    Ok(spans
        .into_iter()
        .map(|(b, cs, ce, ps, pe)| {
            (
                b,
                DeviceRows {
                    sizes: sizes.narrow(0, cs as i64, (ce - cs) as i64),
                    pids: pids.narrow(0, ps as i64, (pe - ps) as i64),
                    scores: scores.narrow(0, ps as i64, (pe - ps) as i64),
                },
            )
        })
        .collect())
}

fn concat_or_single(mut columns: Vec<Tensor>) -> Result<Tensor> {
    if columns.len() == 1 {
        Ok(columns.pop().unwrap())
    } else {
        Ok(Tensor::f_cat(&columns, 0)?)
    }
}

impl ShardedScorer {
    /// Select bounded token batches, then process waves based on the actual
    /// global posting counts before any candidate buffers are allocated.
    pub(super) fn rank_multi_shard_device_assembly(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        k: usize,
        bar: &ProgressBar,
    ) -> Result<Vec<SearchResult>> {
        let n_queries = query.embeddings.size()[0] as usize;
        let batch_limit = self
            .batch_size
            .min((1024 / query.embeddings.size()[1]).max(1)) as usize;
        let max_rows = native_wave_rows()?;
        let force_staging = std::env::var("XTR_WARP_NATIVE_SHARD_STAGING").as_deref() == Ok("1");
        let posting_sizes: Vec<i64> = (&self.index.shared.sizes_compacted).try_into()?;
        let mut results = Vec::with_capacity(n_queries);

        for c in (0..n_queries).step_by(batch_limit) {
            let PreparedBatch {
                batch_queries,
                per_query,
                mut batch_results,
                ..
            } = self.phase_0_batch(query, masks, subsets, c, k, bar, batch_limit)?;
            let totals = per_query
                .iter()
                .map(|qs| -> Result<u64> {
                    let Some(qs) = qs else { return Ok(0) };
                    qs.ids
                        .iter()
                        .filter(|&&id| id >= 0)
                        .try_fold(0u64, |sum, &id| {
                            let count = *posting_sizes
                                .get(id as usize)
                                .context("Selected centroid out of bounds")?;
                            sum.checked_add(u64::try_from(count)?)
                                .context("Query posting count overflow")
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            for range in candidate_waves(totals, max_rows) {
                let input =
                    ReadOnlyTensor(batch_queries.narrow(0, range.start as i64, range.len() as i64));
                self.rank_device_wave(
                    &per_query[range.clone()],
                    &input,
                    subsets,
                    c + range.start,
                    &mut batch_results[range],
                    k,
                    bar,
                    force_staging,
                )?;
            }
            results.extend(batch_results.into_iter().map(Option::unwrap));
        }
        Ok(results)
    }

    fn launch_device_shards(
        &self,
        per_query: &[Option<QueryState>],
        queries: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
    ) -> Result<Vec<(usize, Vec<ShardLane>)>> {
        let cuda_shards: Vec<usize> = (0..self.index.shards.len())
            .filter(|&si| self.index.shards[si].device.is_cuda())
            .collect();
        let launch = |&si: &usize| -> Result<_> {
            let pool = if self.shard_streams.is_empty() {
                self.cuda_streams.as_deref()
            } else {
                self.shard_streams[si].as_deref()
            };
            let lanes = self.launch_cuda_shard_lanes(
                si,
                pool,
                per_query,
                &queries.0,
                subsets,
                c,
                per_query.len(),
            )?;
            // Pool producers are joined inside launch_cuda_shard_lanes. The
            // single-stream case needs the same completion guarantee before
            // a different device or stream can consume its records.
            if pool.is_none_or(|pool| pool.len() <= 1) || lanes.len() <= 1 {
                let Device::Cuda(ordinal) = self.index.shards[si].device else {
                    unreachable!()
                };
                CudaStream::current(i32::try_from(ordinal)?).synchronize();
            }
            Ok((si, lanes))
        };
        if cuda_shards.len() > 1 {
            self.thread_pool
                .install(|| cuda_shards.par_iter().map(launch).collect())
        } else {
            cuda_shards.iter().map(launch).collect()
        }
    }

    fn rank_device_wave(
        &self,
        per_query: &[Option<QueryState>],
        queries: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        batch_results: &mut [Option<SearchResult>],
        k: usize,
        bar: &ProgressBar,
        force_staging: bool,
    ) -> Result<()> {
        let nprobe = self.config.nprobe as usize;
        let batch_len = per_query.len();
        let (cpu_tx, cpu_rx) = std::sync::mpsc::sync_channel(1);
        let mut cuda_outputs = None;
        self.thread_pool.in_place_scope(|scope| {
            let shards = &self.index.shards;
            let decompressors = self.decompressors.clone();
            scope.spawn(move |_| {
                let _ = cpu_tx.send(decompress_cpu_shards(
                    shards,
                    &decompressors,
                    per_query,
                    queries,
                    subsets,
                    nprobe,
                    c,
                    batch_len,
                ));
            });
            cuda_outputs = Some(self.launch_device_shards(per_query, queries, subsets, c));
        });
        let cuda_outputs = cuda_outputs.unwrap()?;
        let cpu_outputs = cpu_rx.recv().context("CPU shard worker disconnected")??;

        let device = self.scoring_device;
        let Device::Cuda(ordinal) = device else {
            unreachable!()
        };
        let runtime = self.index.native_cuda.get(ordinal)?;
        let producer = CudaStream::current(i32::try_from(ordinal)?);
        let producer =
            unsafe { cuda_core::Stream::borrow_raw(producer.native_handle(), &runtime.context) };
        let mut device_rows: Vec<Vec<Option<DeviceRows>>> = (0..batch_len)
            .map(|_| (0..self.index.shards.len()).map(|_| None).collect())
            .collect();
        let mut inputs: Vec<Option<MappedRows>> = (0..batch_len).map(|_| None).collect();
        let result = (|| -> Result<()> {
            for (si, outputs) in cpu_outputs.into_iter().enumerate() {
                for (b, rows) in upload_cpu_shard(outputs, device)? {
                    device_rows[b][si] = Some(rows);
                }
            }
            // Same-device lanes use their original allocation. Remote lanes
            // copy directly to the scoring stream or use the pinned fallback.
            for (si, lanes) in &cuda_outputs {
                if lanes.iter().all(|lane| lane.nt() == 0) {
                    continue;
                }
                let Device::Cuda(source_ordinal) = self.index.shards[*si].device else {
                    unreachable!()
                };
                let transfer = if source_ordinal != ordinal || force_staging {
                    let source = self.index.native_cuda.get(source_ordinal)?;
                    Some(runtime.shard_transfer(&source, force_staging)?)
                } else {
                    None
                };
                let move_to_scoring = |tensor: &Tensor| -> Result<Tensor> {
                    if let Some(transfer) = &transfer {
                        // SAFETY: the source producers were joined before
                        // assembly, and this is the current scoring stream.
                        unsafe { transfer.copy(tensor, &producer) }
                    } else {
                        Ok(tensor.shallow_clone())
                    }
                };
                for lane in lanes {
                    if lane.nt() == 0 {
                        continue;
                    }
                    device_rows[lane.b][*si] = Some(DeviceRows {
                        sizes: move_to_scoring(&lane.sizes)?,
                        pids: move_to_scoring(&lane.passage_ids)?,
                        scores: move_to_scoring(&lane.scores)?,
                    });
                }
            }

            let mut active = Vec::with_capacity(batch_len);
            for (b, shard_rows) in device_rows.iter().enumerate() {
                if batch_results[b].is_some() {
                    continue;
                }
                let qs = per_query[b].as_ref().context("Missing selected query")?;
                let mut sizes = Vec::new();
                let mut pids = Vec::new();
                let mut scores = Vec::new();
                let mut cell_tokens = Vec::<i64>::new();
                for (si, rows) in shard_rows.iter().enumerate() {
                    let Some(rows) = rows else { continue };
                    let cells = &qs.shard_cells[si];
                    ensure!(
                        rows.sizes.numel() == cells.len()
                            && rows.pids.numel() == rows.scores.numel(),
                        "Shard candidate layout mismatch"
                    );
                    if rows.pids.numel() == 0 {
                        continue;
                    }
                    cell_tokens.extend(cells.iter().map(|&cell| qs.token_indices[cell]));
                    sizes.push(rows.sizes.shallow_clone());
                    pids.push(rows.pids.shallow_clone());
                    scores.push(rows.scores.shallow_clone());
                }
                if pids.is_empty() {
                    batch_results[b] = Some(SearchResult {
                        passage_ids: vec![],
                        scores: vec![],
                        query_id: c + b + 1,
                    });
                    bar.inc(1);
                    continue;
                }
                inputs[b] = Some(MappedRows {
                    sizes: ReadOnlyTensor(concat_or_single(sizes)?),
                    pids: ReadOnlyTensor(concat_or_single(pids)?),
                    scores: ReadOnlyTensor(concat_or_single(scores)?),
                    tokens: ReadOnlyTensor(
                        Tensor::f_from_slice(&cell_tokens)?.f_to_device(device)?,
                    ),
                });
                active.push(b);
            }
            if active.is_empty() {
                return Ok(());
            }
            let merge = |b: usize, lane_idx| -> Result<DeferredTopK> {
                let input = inputs[b].as_ref().unwrap();
                let mse = &per_query[b].as_ref().unwrap().mse_estimate;
                let (pids, scores) = self.merger.merge_mapped_cuda(
                    &input.sizes,
                    &input.pids,
                    &input.scores,
                    &input.tokens,
                    mse,
                    k,
                )?;
                Ok(DeferredTopK {
                    pids,
                    scores,
                    lane_idx,
                })
            };
            if let Some(pool) = self
                .cuda_streams
                .as_ref()
                .filter(|p| p.len() > 1 && active.len() > 1)
            {
                // The input arrays were assembled on this thread's scoring stream.
                // Use an event for the fan-out dependency instead of a device sync.
                let event = producer.record_event(None)?;
                for lane in 0..active.len().min(pool.len()) {
                    let stream = pool.get(lane).unwrap();
                    let stream = unsafe {
                        cuda_core::Stream::borrow_raw(stream.native_handle(), &runtime.context)
                    };
                    stream.wait(&event)?;
                }
                let topk = lane_dispatch(
                    pool,
                    ordinal as i32,
                    &self.thread_pool,
                    &active,
                    |_, b, lane| merge(b, lane),
                )?;
                self.drain_native_wave(pool, &active, topk, batch_results, c, bar)?;
            } else {
                let topk = active
                    .iter()
                    .map(|&b| merge(b, 0))
                    .collect::<Result<Vec<_>>>()?;
                self.collect_native_topk(&active, topk, batch_results, c, bar)?;
            }
            Ok(())
        })();
        if result.is_err() {
            // Some input allocations were created on another lane or device.
            // On failure drain every consumer before releasing those owners.
            let mut completed = producer.synchronize().is_ok();
            if let Some(pool) = &self.cuda_streams {
                for lane in 0..pool.len() {
                    let stream = pool.get(lane).unwrap();
                    let stream = unsafe {
                        cuda_core::Stream::borrow_raw(stream.native_handle(), &runtime.context)
                    };
                    completed &= stream.synchronize().is_ok();
                }
            }
            if !completed {
                std::mem::forget((inputs, device_rows, cuda_outputs, runtime, producer));
                return result;
            }
        }
        // Both copy and reduction finished before any source storage is freed.
        drop((inputs, device_rows, cuda_outputs));
        result
    }
}
