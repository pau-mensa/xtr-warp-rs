//! Temporary adapter from the Torch selector to the native packed scorer.

use super::runtime::load_packed_module;
use crate::utils::{cuda_stream::CudaStream, types::IndexShard};
use anyhow::{ensure, Context, Result};
use cuda_core::{
    completion::retain_until_complete, launch_kernel_on_stream, CudaContext, Function, Stream,
};
use std::{ffi::c_void, sync::Arc};
use tch::{Device, Kind, Tensor};

const TILE_ROWS: u32 = 256;

pub(super) fn borrow_current_stream(context: &Arc<CudaContext>) -> Result<Arc<Stream>> {
    // PyTorch uses the device primary context and retains its default and pool
    // streams. Driver launches on the current stream preserve Torch ordering.
    let torch_stream = CudaStream::current(i32::try_from(context.ordinal())?);
    Ok(unsafe { Stream::borrow_raw(torch_stream.native_handle(), context) })
}

pub(crate) struct NativeRangeScorer {
    context: Arc<CudaContext>,
    function: Function,
    max_grid: u32,
    packed_dim: u32,
    dim: usize,
    nbits: u8,
}

impl NativeRangeScorer {
    pub(crate) fn new(ordinal: usize, nbits: u8, dim: usize) -> Result<Self> {
        ensure!(matches!(nbits, 2 | 4), "Invalid residual width");
        let values_per_byte = 8 / nbits as usize;
        ensure!(
            dim > 0 && dim % values_per_byte == 0,
            "Invalid packed embedding dimension"
        );
        let packed_dim = u32::try_from(dim / values_per_byte)?;
        let (context, module) = load_packed_module(ordinal)?;
        let suffix = if dim == 128 { "d128" } else { "generic" };
        let name = format!("xtr_score_ranges_{nbits}bit_{suffix}");
        let function = module
            .load_function(&name)
            .context("Resolving range scoring kernel")?;
        let max_grid = context.launch_limits()?.max_grid_dim().0;
        Ok(Self {
            context,
            function,
            max_grid,
            packed_dim,
            dim,
            nbits,
        })
    }

    /// The selector and validated index layout supply nonnegative posting
    /// ranges, their exclusive prefix offsets, and valid query token IDs.
    /// Return the same flat PID and FP32 score arrays as the Torch scorer.
    pub(crate) fn score_ranges(
        &self,
        shard: &IndexShard,
        begins: &Tensor,
        counts: &Tensor,
        offsets: &Tensor,
        centroid_scores: &Tensor,
        bucket_weights: &Tensor,
        queries: &Tensor,
        nprobe: usize,
        per_cell_tokens: Option<&Tensor>,
        total: i64,
    ) -> Result<(Tensor, Tensor)> {
        let device = shard.device;
        ensure!(
            device == Device::Cuda(self.context.ordinal()),
            "Range scorer device mismatch"
        );
        let pids = &shard.pids_compacted;
        let residuals = &shard.residuals_compacted;
        let pid_width = match pids.kind() {
            Kind::Int => 4u32,
            Kind::Int64 => 8u32,
            _ => anyhow::bail!("Unsupported PID dtype"),
        };
        ensure!(
            pids.dim() == 1
                && residuals.kind() == Kind::Uint8
                && residuals.size() == [pids.size()[0], i64::from(self.packed_dim)]
                && pids.is_contiguous()
                && residuals.is_contiguous()
                && pids.device() == device
                && residuals.device() == device,
            "Invalid compacted CUDA tensor layout"
        );
        let cells = counts.numel();
        ensure!(
            cells > 0 && total > 0 && nprobe > 0,
            "Invalid selected ranges"
        );
        ensure!(
            queries.dim() == 2
                && queries.size()[1] == self.dim as i64
                && queries.device() == device
                && queries.size()[0] > 0,
            "Invalid query tensor layout"
        );
        ensure!(
            bucket_weights.size() == [1 << self.nbits] && bucket_weights.device() == device,
            "Invalid bucket weights"
        );
        let num_tokens = usize::try_from(queries.size()[0])?;
        u32::try_from(num_tokens).context("Token count exceeds kernel ABI")?;
        ensure!(
            per_cell_tokens.is_some() || cells.div_ceil(nprobe) <= num_tokens,
            "Selected ranges exceed query token count"
        );
        for (tensor, len) in [(begins, cells), (counts, cells), (offsets, cells + 1)] {
            ensure!(
                tensor.device() == device
                    && tensor.kind() == Kind::Int64
                    && tensor.size() == [len as i64],
                "Invalid posting range tensor"
            );
        }
        ensure!(
            centroid_scores.numel() == cells && centroid_scores.device() == device,
            "Invalid centroid scores"
        );
        if let Some(tokens) = per_cell_tokens {
            ensure!(tokens.numel() == cells, "Invalid token mapping");
        }

        let mut num_cells = u32::try_from(cells)?;
        let mut nprobe = u32::try_from(nprobe)?;
        let grid =
            u32::try_from(u64::try_from(total)?.div_ceil(u64::from(TILE_ROWS)) + cells as u64)?;
        ensure!(
            grid <= self.max_grid,
            "Selected ranges exceed CUDA grid limits"
        );

        // Scan only the selected cells. The grid's upper bound uses the
        // already available total row count, avoiding a second readback.
        let tile_counts =
            (counts + i64::from(TILE_ROWS - 1)).divide_scalar_mode(i64::from(TILE_ROWS), "trunc");
        let tile_ends = tile_counts.cumsum(0, Kind::Int64).contiguous();
        let begins = begins.contiguous();
        let counts = counts.contiguous();
        let offsets = offsets.contiguous();
        let centroid_scores = centroid_scores.to_kind(Kind::Float).contiguous();
        let tokens = per_cell_tokens.map(|t| t.to_device(device).to_kind(Kind::Int64).contiguous());
        // Reverse the axes of the code's binary representation to put
        // bucket weights in raw packed-code order, entirely on the device.
        let weights = bucket_weights.to_kind(Kind::Float);
        let weights = match self.nbits {
            2 => weights.view([2, 2]).transpose(0, 1).reshape([4]),
            4 => weights
                .view([2, 2, 2, 2])
                .permute([3, 2, 1, 0])
                .reshape([16]),
            _ => unreachable!("Validated residual width"),
        };
        let luts = (queries.to_kind(Kind::Float).unsqueeze(2) * weights.unsqueeze(0)).contiguous();
        let output_pids = Tensor::empty([total], (Kind::Int64, device));
        let output_scores = Tensor::empty([total], (Kind::Float, device));

        let stream = borrow_current_stream(&self.context)?;
        let mut pointers = [
            residuals.data_ptr(),
            pids.data_ptr(),
            luts.data_ptr(),
            begins.data_ptr(),
            counts.data_ptr(),
            offsets.data_ptr(),
            tile_ends.data_ptr(),
            centroid_scores.data_ptr(),
            tokens
                .as_ref()
                .map_or(std::ptr::null_mut(), Tensor::data_ptr),
            output_scores.data_ptr(),
            output_pids.data_ptr(),
        ];
        let mut packed_dim = self.packed_dim;
        let mut pid_width = pid_width;
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|p| std::ptr::from_mut(p).cast())
            .collect();
        args.extend([
            std::ptr::from_mut(&mut num_cells).cast(),
            std::ptr::from_mut(&mut nprobe).cast(),
            std::ptr::from_mut(&mut packed_dim).cast(),
            std::ptr::from_mut(&mut pid_width).cast(),
        ]);
        // SAFETY: the typed, contiguous device tensors match the PTX pointer
        // arguments. Ranges come from validated compacted offsets and the
        // selector's token routing; every tile writes disjoint output rows.
        let launched = unsafe {
            launch_kernel_on_stream(
                &self.function,
                (grid, 1, 1),
                (TILE_ROWS, 1, 1),
                0,
                &stream,
                &mut args,
            )
        };
        // Raw launches are invisible to the Torch allocator. Retain the
        // complete input and output storage plus executable through completion,
        // including on a launch error where completion may be unknown.
        let retained = retain_until_complete(
            (
                pids.shallow_clone(),
                residuals.shallow_clone(),
                luts,
                begins,
                counts,
                offsets,
                tile_ends,
                centroid_scores,
                tokens,
                output_scores.shallow_clone(),
                output_pids.shallow_clone(),
                self.function.clone(),
            ),
            &stream,
        );
        launched.context("Launching native range scorer")?;
        retained.context("Retaining native range scoring allocations")?;
        Ok((output_pids, output_scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::residual::PackedResidualScorer;
    use crate::utils::cuda_stream::{set_current_stream, SavedStream};

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU and CUDA Torch"]
    fn range_scores_match_scalar_reference() -> Result<()> {
        let device = Device::Cuda(0);
        let _saved = SavedStream::save(0);
        let lane = CudaStream::from_pool(0, false);
        set_current_stream(&lane);
        let starts = [0i64, 0, 257, 3, 0, 799];
        let counts = [0i64, 257, 256, 1, 257, 1];
        let offsets = [0i64, 0, 257, 513, 514, 771, 772];
        let mapped_tokens = [2i64, 0, 1, 2, 1, 0];
        let centroid_scores = [0f32, 0.1, 0.2, 0.3, -0.5, 0.6];
        let starts_gpu = Tensor::from_slice(&starts).to_device(device);
        let counts_gpu = Tensor::from_slice(&counts).to_device(device);
        let offsets_gpu = Tensor::from_slice(&offsets).to_device(device);
        let tokens_gpu = Tensor::from_slice(&mapped_tokens).to_device(device);
        let centroid_gpu = Tensor::from_slice(&centroid_scores).to_device(device);
        let total = *offsets.last().unwrap();
        for (dim, nbits) in [(96, 2), (96, 4), (128, 2), (128, 4)] {
            let packed_dim = dim / (8 / nbits as usize);
            let bytes: Vec<u8> = (0..800 * packed_dim)
                .map(|i| (i * 37 + i / 17) as u8)
                .collect();
            let weights: Vec<f32> = (0..1 << nbits).map(|i| (i as f32 - 2.) * 0.02).collect();
            let queries: Vec<f32> = (0..3 * dim)
                .map(|i| (i as f32 * 0.23).sin() * 0.1)
                .collect();
            let query_gpu = Tensor::from_slice(&queries)
                .view([3, dim as i64])
                .to_device(device);
            let weights_gpu = Tensor::from_slice(&weights).to_device(device);
            let native = NativeRangeScorer::new(0, nbits, dim)?;
            for kind in [Kind::Int, Kind::Int64] {
                let base = if kind == Kind::Int64 { 1i64 << 33 } else { 0 };
                let ids: Vec<i64> = (0..800).map(|i| base + i / 3).collect();
                let shard = IndexShard {
                    centroid_start: 0,
                    centroid_end: 1,
                    device,
                    sizes_compacted: Tensor::from_slice(&[800i64]).to_device(device),
                    pids_compacted: Tensor::from_slice(&ids).to_kind(kind).to_device(device),
                    residuals_compacted: Tensor::from_slice(&bytes)
                        .view([800, packed_dim as i64])
                        .to_device(device),
                    offsets_compacted: Tensor::from_slice(&[0i64, 800]).to_device(device),
                    bucket_weights: weights_gpu.shallow_clone(),
                    _mmap_handles: Arc::new(Vec::new()),
                };
                for token_map in [None, Some(&tokens_gpu)] {
                    let (pids, scores) = native.score_ranges(
                        &shard,
                        &starts_gpu,
                        &counts_gpu,
                        &offsets_gpu,
                        &centroid_gpu,
                        &weights_gpu,
                        &query_gpu,
                        2,
                        token_map,
                        total,
                    )?;
                    let pids: Vec<i64> = pids.to_device(Device::Cpu).try_into()?;
                    let scores: Vec<f32> = scores.to_device(Device::Cpu).try_into()?;
                    assert_eq!(pids.len(), total as usize);
                    assert_eq!(scores.len(), total as usize);
                    for cell in 0..starts.len() {
                        let token = if token_map.is_some() {
                            mapped_tokens[cell] as usize
                        } else {
                            cell / 2
                        };
                        let reference = PackedResidualScorer::new(
                            &queries[token * dim..(token + 1) * dim],
                            &weights,
                            nbits,
                        )?;
                        for i in 0..counts[cell] as usize {
                            let source = starts[cell] as usize + i;
                            let output = offsets[cell] as usize + i;
                            let expected = reference.score(
                                &bytes[source * packed_dim..(source + 1) * packed_dim],
                                centroid_scores[cell],
                            )?;
                            assert_eq!(pids[output], ids[source]);
                            assert!((scores[output] - expected).abs() <= 1e-6,
                                "D={dim}, nbits={nbits}, cell={cell}, row={source}: {} vs {expected}", scores[output]);
                        }
                    }
                }
            }
        }
        lane.synchronize();
        Ok(())
    }
}
