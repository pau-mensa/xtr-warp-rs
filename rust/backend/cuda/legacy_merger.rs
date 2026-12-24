//! One-sort PID reduction using the existing Torch sort and top-k.

use super::{legacy::borrow_current_stream, legacy_runtime::NativeDeviceRuntime};
use anyhow::{ensure, Context, Result};
use cuda_core::{
    completion::retain_until_complete, launch_kernel_on_stream, CudaContext, Function,
};
use std::{ffi::c_void, sync::Arc};
use tch::{Device, Kind, Tensor};

const BLOCK_SIZE: u32 = 256;

pub(crate) struct NativePidMerger {
    context: Arc<CudaContext>,
    reduce: Function,
    reduce_mapped: Function,
    max_grid: u32,
}

impl NativePidMerger {
    pub(crate) fn new(runtime: &NativeDeviceRuntime) -> Result<Self> {
        let reduce = runtime.function("xtr_reduce_pid_runs")?;
        let reduce_mapped = runtime.function("xtr_reduce_pid_runs_mapped")?;
        Ok(Self {
            context: runtime.context.clone(),
            reduce,
            reduce_mapped,
            max_grid: runtime.max_grid.0,
        })
    }

    /// Candidate sizes describe consecutive cells in token-major order, or
    /// arbitrary shard order with an explicit token ID per cell. The
    /// selector and candidate assembly guarantee nonnegative sizes
    /// whose sum is the number of records. Sorting full i64 PIDs keeps all
    /// tokens for a document contiguous without a checked PID/token product.
    pub(crate) fn merge(
        &self,
        sizes: &Tensor,
        pids: &Tensor,
        scores: &Tensor,
        mse_estimates: &Tensor,
        nprobe: usize,
        budget: usize,
        cell_tokens: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let device = Device::Cuda(self.context.ordinal());
        ensure!(
            sizes.dim() == 1
                && pids.dim() == 1
                && scores.size() == pids.size()
                && mse_estimates.dim() == 1,
            "Invalid merger tensor shapes"
        );
        ensure!(
            [sizes, pids, scores, mse_estimates]
                .iter()
                .all(|t| t.device() == device),
            "Merger tensors must belong to its CUDA device"
        );
        let mut rows =
            u32::try_from(pids.numel()).context("Candidate count exceeds native merger ABI")?;
        let mut cells = u32::try_from(sizes.numel())?;
        let mut nprobe = u32::try_from(nprobe)?;
        ensure!(
            rows > 0 && cells > 0 && nprobe > 0,
            "Invalid candidate ranges"
        );
        let mut tokens = cells.div_ceil(nprobe);
        let cell_tokens = if let Some(mapping) = cell_tokens {
            ensure!(
                mapping.device() == device
                    && mapping.size() == sizes.size()
                    && mapping.kind() == Kind::Int64,
                "Invalid merger cell token mapping"
            );
            tokens = u32::try_from(mse_estimates.numel())?;
            ensure!(tokens > 0, "Mapped candidate ranges require query tokens");
            Some(mapping.contiguous())
        } else {
            None
        };
        let grid = rows.div_ceil(BLOCK_SIZE);
        ensure!(
            grid <= self.max_grid,
            "Candidate count exceeds CUDA grid limits"
        );

        let (sorted_pids, sorted_rows) = pids.to_kind(Kind::Int64).sort(0, false);
        // Binary-search these small cell boundaries from each sorted row's
        // original index. No expanded per-embedding token array is needed.
        let cell_ends = sizes.cumsum(0, Kind::Int64).contiguous();
        let scores = scores.to_kind(Kind::Float).contiguous();
        let mut mse = mse_estimates.to_kind(Kind::Float);
        let num_tokens = i64::from(tokens);
        if mse.size()[0] < num_tokens {
            let pad = Tensor::zeros([num_tokens - mse.size()[0]], (Kind::Float, device));
            mse = Tensor::cat(&[mse, pad], 0);
        }
        let mse = mse.narrow(0, 0, num_tokens).contiguous();
        let sum_mse = mse.sum(Kind::Float);
        let keys = Tensor::empty([i64::from(rows)], (Kind::Int64, device));
        let stream = borrow_current_stream(&self.context)?;
        let mut pointers = vec![
            sorted_pids.data_ptr(),
            sorted_rows.data_ptr(),
            scores.data_ptr(),
            cell_ends.data_ptr(),
            mse.data_ptr(),
            sum_mse.data_ptr(),
            keys.data_ptr(),
        ];
        let function = if let Some(mapping) = cell_tokens.as_ref() {
            pointers.insert(4, mapping.data_ptr());
            &self.reduce_mapped
        } else {
            &self.reduce
        };
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast())
            .collect();
        args.extend([
            std::ptr::from_mut(&mut rows).cast(),
            std::ptr::from_mut(&mut cells).cast(),
            std::ptr::from_mut(&mut nprobe).cast(),
            std::ptr::from_mut(&mut tokens).cast(),
        ]);
        // SAFETY: sort returns contiguous PID and index vectors, the cell
        // prefix covers every row, and every thread owns its output position.
        let launched = unsafe {
            launch_kernel_on_stream(
                function,
                (grid, 1, 1),
                (BLOCK_SIZE, 1, 1),
                0,
                &stream,
                &mut args,
            )
        };
        let retained = retain_until_complete(
            (
                sorted_pids.shallow_clone(),
                sorted_rows,
                scores,
                cell_ends,
                cell_tokens,
                mse,
                sum_mse,
                keys.shallow_clone(),
                function.clone(),
            ),
            &stream,
        );
        launched.context("Launching native PID reduction")?;
        retained.context("Retaining native reduction allocations")?;

        let take = budget.min(rows as usize) as i64;
        let (top_keys, top_indices) = keys.topk(take, 0, true, true);
        let invalid = top_keys.eq(i64::MIN);
        let top_pids = sorted_pids
            .index_select(0, &top_indices)
            .masked_fill(&invalid, -1i64);
        // Invert the IEEE-754 score-to-signed-order transform used by the
        // device kernel. The low 32 bits encode the PID position for ties.
        let ordered = top_keys
            .bitwise_right_shift_tensor_scalar(32)
            .to_kind(Kind::Int);
        let bits = ordered
            .bitwise_xor(0x7fff_ffff)
            .where_self(&ordered.lt(0), &ordered);
        let top_scores = bits
            .view_dtype(Kind::Float)
            .masked_fill(&invalid, f64::NEG_INFINITY);
        Ok((top_pids, top_scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU and CUDA Torch"]
    fn pid_runs_match_reference_and_break_ties_by_pid() -> Result<()> {
        let device = Device::Cuda(0);
        let runtime = NativeDeviceRuntime::new(0)?;
        let native = NativePidMerger::new(&runtime)?;
        let (large_a, large_b) = (i64::MAX - 4, i64::MAX - 3);
        let nprobe = 2;
        let tokens = 70;
        let mse = vec![-0.125f32; tokens];
        let mut sizes = Vec::<i32>::new();
        let mut pids = Vec::new();
        let mut scores = Vec::new();
        let mut maxima = BTreeMap::<i64, Vec<f32>>::new();
        for token in 0..tokens {
            for probe in 0..nprobe {
                let mut records = Vec::new();
                if token % 3 == 0 {
                    records.extend([(large_a, 0.125), (large_b, 0.125), (6, -0.5), (7, -0.5)]);
                }
                if token == 0 && probe == 0 {
                    // A PID run spanning blocks and multiple duplicates for
                    // one token must produce one maximum contribution.
                    records.extend(std::iter::repeat((large_a, 0.125)).take(777));
                    records.extend([(8, f32::NAN), (9, f32::INFINITY), (-1, 100.)]);
                }
                if token == tokens - 1 && probe == 1 {
                    records.extend([(2, 10.0), (6, -0.25), (7, -0.25)]);
                }
                sizes.push(records.len() as i32);
                for (pid, score) in records {
                    pids.push(pid);
                    scores.push(score);
                    if pid >= 0 && !matches!(pid, 8 | 9) {
                        let per_token = maxima.entry(pid).or_insert_with(|| mse.clone());
                        per_token[token] = per_token[token].max(score);
                    }
                }
            }
        }
        let mut expected: Vec<_> = maxima
            .into_iter()
            .map(|(pid, per_token)| (pid, per_token.into_iter().sum::<f32>()))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let sizes = Tensor::from_slice(&sizes).to_device(device);
        let pids = Tensor::from_slice(&pids).to_device(device);
        let scores = Tensor::from_slice(&scores).to_device(device);
        let mse = Tensor::from_slice(&mse).to_device(device);
        for budget in [1, 2, 5, 12] {
            let (top_pids, top_scores) =
                native.merge(&sizes, &pids, &scores, &mse, nprobe, budget, None)?;
            let top_pids: Vec<i64> = top_pids.to_device(Device::Cpu).try_into()?;
            let top_scores: Vec<f32> = top_scores.to_device(Device::Cpu).try_into()?;
            for (i, (&pid, &score)) in top_pids.iter().zip(&top_scores).enumerate() {
                if let Some(&(expected_pid, expected_score)) = expected.get(i) {
                    assert_eq!(pid, expected_pid);
                    assert_eq!(score, expected_score);
                } else {
                    assert_eq!(pid, -1);
                    assert_eq!(score, f32::NEG_INFINITY);
                }
            }
        }
        Ok(())
    }
}
