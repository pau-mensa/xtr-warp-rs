//! Device MSE estimation and probe emission from the current Torch top-k.

use super::{legacy::borrow_current_stream, legacy_runtime::NativeDeviceRuntime};
use crate::utils::types::SelectedCentroids;
use anyhow::{ensure, Context, Result};
use cuda_core::{
    completion::retain_until_complete, launch_kernel_on_stream, CudaContext, Function,
};
use std::{ffi::c_void, sync::Arc};
use tch::{Device, Kind, Tensor};

const BLOCK_SIZE: u32 = 128;
const INITIAL_PREFIX: i64 = 128;

struct RankedSelection {
    keys: Function,
    adaptive: bool,
}

pub(crate) struct NativeCentroidSelector {
    context: Arc<CudaContext>,
    select: Function,
    max_grid: u32,
    ranked: Option<RankedSelection>,
}

impl NativeCentroidSelector {
    pub(crate) fn new(runtime: &NativeDeviceRuntime, mode: &str) -> Result<Self> {
        let ranked = match mode {
            "1" => None,
            "ranked" | "prefix" => Some(RankedSelection {
                keys: runtime.function("xtr_centroid_rank_keys")?,
                adaptive: mode == "prefix",
            }),
            _ => anyhow::bail!("Unknown native selector mode {mode}"),
        };
        let select = runtime.function(if ranked.is_some() {
            "xtr_select_prefix"
        } else {
            "xtr_select_centroids"
        })?;
        Ok(Self {
            context: runtime.context.clone(),
            select,
            max_grid: runtime.max_grid.0,
            ranked,
        })
    }

    pub(crate) fn select(
        &self,
        query_mask: &Tensor,
        centroid_scores: &Tensor,
        sizes: &Tensor,
        bound: i64,
        nprobe: i64,
        t_prime: i64,
        threshold: f32,
    ) -> Result<SelectedCentroids> {
        let device = Device::Cuda(self.context.ordinal());
        ensure!(
            query_mask.dim() == 1 && centroid_scores.dim() == 2 && sizes.dim() == 1,
            "Invalid centroid selection tensor shapes"
        );
        let num_tokens = query_mask.size()[0];
        let num_centroids = sizes.size()[0];
        ensure!(
            centroid_scores.size() == [num_tokens, num_centroids]
                && [query_mask, centroid_scores, sizes]
                    .iter()
                    .all(|t| t.device() == device),
            "Invalid centroid selection tensor layout"
        );
        ensure!(
            nprobe >= 0 && nprobe <= bound && bound <= num_centroids,
            "Invalid centroid selection limits"
        );
        i32::try_from(num_centroids).context("Centroid count exceeds selected ID ABI")?;
        let output_cells = num_tokens
            .checked_mul(nprobe)
            .context("Selected cell count overflow")?;
        if bound == 0 || num_tokens == 0 {
            return Ok(SelectedCentroids {
                centroid_ids: Tensor::zeros([output_cells], (Kind::Int, device)),
                scores: Tensor::zeros([output_cells], (Kind::Float, device)),
                valid_cells: Tensor::zeros([output_cells], (Kind::Bool, device)),
                mse_estimate: Tensor::zeros([num_tokens], (Kind::Float, device)),
            });
        }
        if let Some(ranked) = &self.ranked {
            return self.select_ranked(
                ranked,
                query_mask,
                centroid_scores,
                sizes,
                bound,
                nprobe,
                t_prime,
                threshold,
            );
        }
        let mut tokens = u32::try_from(num_tokens)?;
        let grid = tokens.div_ceil(BLOCK_SIZE);
        ensure!(
            grid <= self.max_grid,
            "Token count exceeds CUDA grid limits"
        );

        // The entire padded token batch has known shape. Top-k stays on
        // device, including masked rows, so no nonzero/count readbacks are needed.
        let (top_values, top_indices) = centroid_scores
            .to_kind(Kind::Float)
            .topk(bound, 1, true, true);
        let query_mask = query_mask.to_kind(Kind::Bool).contiguous();
        let sizes = sizes.to_kind(Kind::Int64).contiguous();
        let ids = Tensor::empty([output_cells], (Kind::Int, device));
        let scores = Tensor::empty([output_cells], (Kind::Float, device));
        let valid = Tensor::empty([output_cells], (Kind::Bool, device));
        let mse = Tensor::empty([num_tokens], (Kind::Float, device));
        let stream = borrow_current_stream(&self.context)?;
        let mut pointers = [
            top_values.data_ptr(),
            top_indices.data_ptr(),
            sizes.data_ptr(),
            query_mask.data_ptr(),
            ids.data_ptr(),
            scores.data_ptr(),
            valid.data_ptr(),
            mse.data_ptr(),
        ];
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast())
            .collect();
        let mut bound = u32::try_from(bound)?;
        let mut nprobe = u32::try_from(nprobe)?;
        let mut t_prime = t_prime;
        let mut threshold = threshold;
        args.extend([
            std::ptr::from_mut(&mut tokens).cast(),
            std::ptr::from_mut(&mut bound).cast(),
            std::ptr::from_mut(&mut nprobe).cast(),
            std::ptr::from_mut(&mut t_prime).cast(),
            std::ptr::from_mut(&mut threshold).cast(),
        ]);
        // SAFETY: top-k supplies valid centroid IDs and contiguous FP32/64-bit
        // results. The bool mask and validity output are one byte per element.
        // Each token owns its probe segment and one MSE entry.
        let launched = unsafe {
            launch_kernel_on_stream(
                &self.select,
                (grid, 1, 1),
                (BLOCK_SIZE, 1, 1),
                0,
                &stream,
                &mut args,
            )
        };
        let retained = retain_until_complete(
            (
                top_values,
                top_indices,
                sizes,
                query_mask,
                ids.shallow_clone(),
                scores.shallow_clone(),
                valid.shallow_clone(),
                mse.shallow_clone(),
                self.select.clone(),
            ),
            &stream,
        );
        launched.context("Launching native centroid selection")?;
        retained.context("Retaining native selection allocations")?;
        Ok(SelectedCentroids {
            centroid_ids: ids,
            scores,
            valid_cells: valid,
            mse_estimate: mse,
        })
    }

    fn select_ranked(
        &self,
        ranked: &RankedSelection,
        query_mask: &Tensor,
        centroid_scores: &Tensor,
        sizes: &Tensor,
        bound: i64,
        nprobe: i64,
        t_prime: i64,
        threshold: f32,
    ) -> Result<SelectedCentroids> {
        let device = Device::Cuda(self.context.ordinal());
        let num_tokens = query_mask.size()[0];
        let num_centroids = sizes.size()[0];
        let scores = centroid_scores.to_kind(Kind::Float).contiguous();
        let keys = Tensor::empty([num_tokens, num_centroids], (Kind::Int64, device));
        let mut count = u64::try_from(scores.numel())?;
        let key_grid = u32::try_from(count.div_ceil(u64::from(BLOCK_SIZE)))?;
        let token_grid = u32::try_from(num_tokens)?;
        ensure!(
            key_grid <= self.max_grid && token_grid <= self.max_grid,
            "Ranked selection exceeds CUDA grid limits"
        );
        let mut centroids = u32::try_from(num_centroids)?;
        let stream = borrow_current_stream(&self.context)?;
        let mut scores_ptr = scores.data_ptr();
        let mut keys_ptr = keys.data_ptr();
        let mut args = [
            std::ptr::from_mut(&mut scores_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut keys_ptr).cast(),
            std::ptr::from_mut(&mut count).cast(),
            std::ptr::from_mut(&mut centroids).cast(),
        ];
        // SAFETY: scores and keys have identical contiguous element counts,
        // and each key thread owns exactly one output position.
        let launched = unsafe {
            launch_kernel_on_stream(
                &ranked.keys,
                (key_grid, 1, 1),
                (BLOCK_SIZE, 1, 1),
                0,
                &stream,
                &mut args,
            )
        };
        let retained =
            retain_until_complete((scores, keys.shallow_clone(), ranked.keys.clone()), &stream);
        launched.context("Launching centroid rank-key construction")?;
        retained.context("Retaining centroid rank-key allocations")?;

        let prefix = if ranked.adaptive {
            bound.min(nprobe.max(INITIAL_PREFIX))
        } else {
            bound
        };
        let (top_keys, top_indices) = keys.topk(prefix, 1, true, true);
        let query_mask = query_mask.to_kind(Kind::Bool).contiguous();
        let sizes = sizes.to_kind(Kind::Int64).contiguous();
        let output_cells = num_tokens * nprobe;
        let ids = Tensor::empty([output_cells], (Kind::Int, device));
        let scores = Tensor::empty([output_cells], (Kind::Float, device));
        let valid = Tensor::empty([output_cells], (Kind::Bool, device));
        let mse = Tensor::empty([num_tokens], (Kind::Float, device));
        let mut pointers = [
            keys.data_ptr(),
            top_keys.data_ptr(),
            top_indices.data_ptr(),
            sizes.data_ptr(),
            query_mask.data_ptr(),
            ids.data_ptr(),
            scores.data_ptr(),
            valid.data_ptr(),
            mse.data_ptr(),
        ];
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast())
            .collect();
        let mut bound = u32::try_from(bound)?;
        let mut prefix = u32::try_from(prefix)?;
        let mut nprobe = u32::try_from(nprobe)?;
        let mut t_prime = t_prime;
        let mut threshold = threshold;
        args.extend([
            std::ptr::from_mut(&mut centroids).cast(),
            std::ptr::from_mut(&mut bound).cast(),
            std::ptr::from_mut(&mut prefix).cast(),
            std::ptr::from_mut(&mut nprobe).cast(),
            std::ptr::from_mut(&mut t_prime).cast(),
            std::ptr::from_mut(&mut threshold).cast(),
        ]);
        // SAFETY: the grid has one block of 128 lanes per token. Key and
        // posting-count tensors cover the original centroid rows, and top-k
        // supplies valid indices. Each block owns disjoint probe/MSE outputs.
        let launched = unsafe {
            launch_kernel_on_stream(
                &self.select,
                (token_grid, 1, 1),
                (BLOCK_SIZE, 1, 1),
                0,
                &stream,
                &mut args,
            )
        };
        let retained = retain_until_complete(
            (
                keys,
                top_keys,
                top_indices,
                sizes,
                query_mask,
                ids.shallow_clone(),
                scores.shallow_clone(),
                valid.shallow_clone(),
                mse.shallow_clone(),
                self.select.clone(),
            ),
            &stream,
        );
        launched.context("Launching ranked centroid selection")?;
        retained.context("Retaining ranked selection allocations")?;
        Ok(SelectedCentroids {
            centroid_ids: ids,
            scores,
            valid_cells: valid,
            mse_estimate: mse,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU and CUDA Torch"]
    fn selector_matches_inclusive_mse_and_validity_reference() -> Result<()> {
        let device = Device::Cuda(0);
        let runtime = NativeDeviceRuntime::new(0)?;
        let native = NativeCentroidSelector::new(&runtime, "1")?;
        let scores = [
            0.8f32,
            0.7,
            0.6,
            0.5,
            0.4,
            0.3,
            -0.1,
            -0.2,
            -0.3,
            -0.4,
            -0.5,
            -0.6,
            0.0,
            -0.1,
            -0.2,
            -0.3,
            -0.4,
            -0.5,
            0.8,
            0.7,
            0.6,
            0.5,
            0.4,
            0.3,
            0.1,
            0.2,
            0.8,
            0.3,
            0.4,
            0.9,
            0.8,
            f32::NAN,
            0.6,
            0.5,
            0.4,
            0.3,
        ];
        let counts = [0i64, 5, 0, 7, 3, 9];
        let mask = [true, true, true, false, true, true];
        let score_tensor = Tensor::from_slice(&scores).view([6, 6]).to_device(device);
        let counts_tensor = Tensor::from_slice(&counts).to_device(device);
        let mask_tensor = Tensor::from_slice(&mask).to_device(device);
        for (bound, nprobe) in [(1i64, 1i64), (4, 2), (6, 6)] {
            for target in [0, 5, 6, 9, 999] {
                let selected = native.select(
                    &mask_tensor,
                    &score_tensor,
                    &counts_tensor,
                    bound,
                    nprobe,
                    target,
                    0.0,
                )?;
                let ids: Vec<i32> = selected.centroid_ids.to_device(Device::Cpu).try_into()?;
                let values: Vec<f32> = selected.scores.to_device(Device::Cpu).try_into()?;
                let validity: Vec<i32> = selected
                    .valid_cells
                    .to_kind(Kind::Int)
                    .to_device(Device::Cpu)
                    .try_into()?;
                let mse: Vec<f32> = selected.mse_estimate.to_device(Device::Cpu).try_into()?;
                for token in 0..mask.len() {
                    let mut top: Vec<usize> = (0..counts.len()).collect();
                    let row = &scores[token * counts.len()..(token + 1) * counts.len()];
                    top.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                    let active = mask[token] && row[top[0]] >= 0.0;
                    let expected_mse = if active {
                        let mut cumulative = 0;
                        let prefix = &top[..bound as usize];
                        let rank = prefix
                            .iter()
                            .position(|&id| {
                                cumulative += counts[id];
                                cumulative >= target
                            })
                            .unwrap_or(prefix.len() - 1);
                        row[prefix[rank]]
                    } else {
                        0.0
                    };
                    assert_eq!(mse[token], expected_mse);
                    for i in 0..nprobe as usize {
                        let pos = token * nprobe as usize + i;
                        assert_eq!(validity[pos], i32::from(active));
                        assert_eq!(ids[pos], if active { top[i] as i32 } else { 0 });
                        assert_eq!(values[pos], if active { row[top[i]] } else { 0.0 });
                    }
                }
            }
        }
        let empty = native.select(
            &mask_tensor.narrow(0, 0, 0),
            &score_tensor.narrow(0, 0, 0),
            &counts_tensor,
            4,
            2,
            5,
            0.0,
        )?;
        assert_eq!(empty.centroid_ids.numel(), 0);
        assert_eq!(empty.mse_estimate.numel(), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU and CUDA Torch"]
    fn prefix_fallback_matches_stable_full_bound() -> Result<()> {
        let device = Device::Cuda(0);
        let runtime = NativeDeviceRuntime::new(0)?;
        let full = NativeCentroidSelector::new(&runtime, "ranked")?;
        let adaptive = NativeCentroidSelector::new(&runtime, "prefix")?;
        let centroids = 513usize;
        let counts: Vec<i64> = (0..centroids)
            .map(|i| if i % 7 == 0 { 0 } else { (i % 5 + 1) as i64 })
            .collect();
        let mask = [true, true, true, false, true, true];
        let mut scores = Vec::new();
        for token in 0..mask.len() {
            for i in 0..centroids {
                let score = match token {
                    0 => 0.9 - i as f32 * 0.003,
                    1 => 0.5,
                    2 => -0.5 + (i % 17) as f32 * 0.02,
                    3 => 1.0,
                    4 => -2.0,
                    _ if i == 3 => f32::NAN,
                    _ => 0.9,
                };
                scores.push(score);
            }
        }
        let scores_gpu = Tensor::from_slice(&scores)
            .view([mask.len() as i64, centroids as i64])
            .to_device(device);
        let counts_gpu = Tensor::from_slice(&counts).to_device(device);
        let mask_gpu = Tensor::from_slice(&mask).to_device(device);
        // These targets exercise early hits, the inclusive boundary, fallback
        // to an interior rank and fallback to the bound's final rank. The all-
        // tied token also spans the prefix boundary and unequal posting sizes.
        for (bound, nprobe) in [(64i64, 4i64), (300, 4), (300, 130), (513, 8)] {
            for target in [0, 5, 400, 900, 9999] {
                for native in [&full, &adaptive] {
                    let selected = native.select(
                        &mask_gpu,
                        &scores_gpu,
                        &counts_gpu,
                        bound,
                        nprobe,
                        target,
                        -1.0,
                    )?;
                    let ids: Vec<i32> = selected.centroid_ids.to_device(Device::Cpu).try_into()?;
                    let values: Vec<f32> = selected.scores.to_device(Device::Cpu).try_into()?;
                    let validity: Vec<i32> = selected
                        .valid_cells
                        .to_kind(Kind::Int)
                        .to_device(Device::Cpu)
                        .try_into()?;
                    let mse: Vec<f32> = selected.mse_estimate.to_device(Device::Cpu).try_into()?;
                    for token in 0..mask.len() {
                        let row = &scores[token * centroids..(token + 1) * centroids];
                        let mut order: Vec<usize> = (0..centroids).collect();
                        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
                        let active = mask[token] && row[order[0]] >= -1.0;
                        let expected_mse = if active {
                            let mut cumulative = 0;
                            let prefix = &order[..bound as usize];
                            let rank = prefix
                                .iter()
                                .position(|&id| {
                                    cumulative += counts[id];
                                    cumulative >= target
                                })
                                .unwrap_or(prefix.len() - 1);
                            row[prefix[rank]]
                        } else {
                            0.0
                        };
                        assert_eq!(
                            mse[token],
                            expected_mse,
                            "mode adaptive={}, token={token}, target={target}, bound={bound}",
                            native.ranked.as_ref().unwrap().adaptive
                        );
                        for i in 0..nprobe as usize {
                            let pos = token * nprobe as usize + i;
                            assert_eq!(validity[pos], i32::from(active));
                            assert_eq!(ids[pos], if active { order[i] as i32 } else { 0 });
                            assert_eq!(values[pos], if active { row[order[i]] } else { 0.0 });
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
