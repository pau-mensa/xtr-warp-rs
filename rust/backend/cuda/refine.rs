//! CUDA-owned shared posting map and Stage-2 packed exact MaxSim refinement.

use super::{
    dense::launch_dense, index::DocumentIds, query::QueryInput, selector::Runs, CudaIndex,
    CudaRuntime, DenseKernel,
};
use crate::storage::{
    compacted::decode_pid,
    posting_map::{compute_inv_norm_scale, reorder_weights, sample_ref_indices, HostPostingLayout},
};
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, Function, Module, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const LANES: u32 = 256;
const REFINE_LANES: u32 = 128;
const TILE: u32 = 256;
const CANDS_PER_BLOCK: u32 = 4;
const INV_NORM_BATCH: usize = 65_536;

pub(super) struct RefineKernels {
    inv_norms_sample: Function,
    inv_norms_quantize: Function,
    select_slots: Function,
    refine_1bit_nib_d96: Function,
    refine_1bit_nib_d128: Function,
    refine_2bit_d96: Function,
    refine_2bit_d128: Function,
    refine_2bit_generic: Function,
    refine_4bit_d96: Function,
    refine_4bit_d128: Function,
    refine_4bit_generic: Function,
    epilogue_fused: Function,
    #[cfg(feature = "native-python")]
    combine_maxima: Function,
    reduce_maxima: Function,
    accumulate_tile: Function,
    pack_keys: Function,
    sort_tiles: Function,
}

impl RefineKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            inv_norms_sample: module.load_function("xtr_posting_inv_norms_sample")?,
            inv_norms_quantize: module.load_function("xtr_posting_inv_norms_quantize")?,
            select_slots: module.load_function("xtr_select_refine_slots")?,
            refine_1bit_nib_d96: module.load_function("xtr_refine_1bit_nib_d96")?,
            refine_1bit_nib_d128: module.load_function("xtr_refine_1bit_nib_d128")?,
            refine_2bit_d96: module.load_function("xtr_refine_2bit_d96")?,
            refine_2bit_d128: module.load_function("xtr_refine_2bit_d128")?,
            refine_2bit_generic: module.load_function("xtr_refine_2bit_generic")?,
            refine_4bit_d96: module.load_function("xtr_refine_4bit_d96")?,
            refine_4bit_d128: module.load_function("xtr_refine_4bit_d128")?,
            refine_4bit_generic: module.load_function("xtr_refine_4bit_generic")?,
            epilogue_fused: module.load_function("xtr_refine_epilogue_fused")?,
            #[cfg(feature = "native-python")]
            combine_maxima: module.load_function("xtr_combine_refine_maxima")?,
            reduce_maxima: module.load_function("xtr_reduce_refine_maxima")?,
            accumulate_tile: module.load_function("xtr_accumulate_refine_tile")?,
            pack_keys: module.load_function("xtr_pack_refine_keys")?,
            sort_tiles: module.load_function("xtr_sort_refine_tiles")?,
        })
    }

    fn refine_kernel(&self, nbits: u8, dim: usize) -> Result<(&Function, usize)> {
        match (nbits, dim) {
            (1, 96) => Ok((&self.refine_1bit_nib_d96, 8)),
            (1, 128) => Ok((&self.refine_1bit_nib_d128, 8)),
            (1, _) => Ok((&self.refine_4bit_generic, 1)),
            (2, 96) => Ok((&self.refine_2bit_d96, 8)),
            (2, 128) => Ok((&self.refine_2bit_d128, 8)),
            (2, _) => Ok((&self.refine_2bit_generic, 1)),
            (4, 96) => Ok((&self.refine_4bit_d96, 4)),
            (4, 128) => Ok((&self.refine_4bit_d128, 4)),
            (4, _) => Ok((&self.refine_4bit_generic, 1)),
            _ => anyhow::bail!("Unsupported residual width {nbits} for CUDA refinement"),
        }
    }
}

/// Device-resident shared posting map tied to one immutable `CudaIndex` snapshot.
pub struct CudaPostingMap {
    pub(super) block_directory: DeviceBuffer<u32>,
    pub(super) doc_offsets: DeviceBuffer<u32>,
    pub(super) refs: DeviceBuffer<u32>,
    pub(super) inv_norm_scales: DeviceBuffer<u8>,
    pub(super) reordered_weights: DeviceBuffer<f32>,
    pub(super) scale_min: f32,
    pub(super) scale_step: f32,
}

impl CudaPostingMap {
    /// Build the shared posting map directly from an immutable `CudaIndex` snapshot
    /// with bounded host and device scratch (< 64 MiB extra VRAM).
    pub(super) fn build(index: &CudaIndex, scale_override: Option<(f32, f32)>) -> Result<Self> {
        let stream = &index.runtime.compute_stream;
        let host_pids = if index.pids.is_empty() {
            Vec::new()
        } else {
            index.pids.to_host_vec(stream)?
        };
        let slot_of = |row: usize| -> Option<usize> {
            let pid = decode_pid(&host_pids[row * 4..(row + 1) * 4]);
            if pid < 0 {
                return None;
            }
            match &index.document_ids {
                DocumentIds::Dense(count) => {
                    let slot = usize::try_from(pid).ok()?;
                    (slot < *count as usize).then_some(slot)
                },
                DocumentIds::Sparse(ids) => ids.binary_search(&pid).ok(),
            }
        };
        let layout = HostPostingLayout::build(
            &index.local_cell_sizes,
            index.documents.count as usize,
            slot_of,
        )?;
        drop(host_pids);

        let host_weights = index.weights.to_host_vec(stream)?;
        let reordered = reorder_weights(&host_weights, index.metadata.nbits)?;

        let flat_dir: Vec<u32> = layout
            .block_directory
            .iter()
            .flat_map(|pair| *pair)
            .collect();
        let block_directory = DeviceBuffer::from_host(stream, &flat_dir)?;
        let doc_offsets = DeviceBuffer::from_host(stream, &layout.doc_offsets)?;
        let refs = DeviceBuffer::from_host(stream, &layout.refs)?;
        let reordered_weights = DeviceBuffer::from_host(stream, &reordered)?;
        let total_refs = layout.refs.len();
        if index.metadata.cap_codec.is_some() {
            // CapCodec reconstructed vectors already have exact unit norm, so
            // omit inv_norm_scales (saving 1N bytes of VRAM).
            let inv_norm_scales = DeviceBuffer::<u8>::zeroed(stream, 0)?;
            return Ok(Self {
                block_directory,
                doc_offsets,
                refs,
                inv_norm_scales,
                reordered_weights,
                scale_min: 1.0,
                scale_step: 0.0,
            });
        }
        // SAFETY: every byte in inv_norm_scales is initialized by the quantization
        // kernel on this stream before the posting map is returned.
        let inv_norm_scales =
            unsafe { DeviceBuffer::<u8>::uninitialized_async(stream, total_refs)? };

        let (scale_min, scale_step) = if total_refs == 0 {
            scale_override.unwrap_or((0.9f32, 0.2f32 / 255.0))
        } else {
            let dim = u32::try_from(index.metadata.dim)?;
            let packed_dim =
                u32::try_from(index.metadata.dim / (8 / usize::from(index.metadata.nbits)))?;

            let (mut scale_min, mut scale_step) = match scale_override {
                Some(pair) => pair,
                None => {
                    let sample = sample_device_inv_norms(
                        index,
                        &reordered_weights,
                        &block_directory,
                        &refs,
                        total_refs,
                    )?;
                    compute_inv_norm_scale(&sample)
                },
            };

            for offset in (0..total_refs).step_by(INV_NORM_BATCH) {
                let count = INV_NORM_BATCH.min(total_refs - offset);
                let mut ptrs = [
                    index.centroids.centroids.cu_deviceptr(),
                    index.residuals.cu_deviceptr(),
                    reordered_weights.cu_deviceptr(),
                    block_directory.cu_deviceptr(),
                    refs.cu_deviceptr(),
                    inv_norm_scales.cu_deviceptr(),
                ];
                let mut u32s = [
                    u32::try_from(offset)?,
                    u32::try_from(count)?,
                    dim,
                    packed_dim,
                ];
                let mut args = ptrs
                    .iter_mut()
                    .map(arg)
                    .chain(u32s.iter_mut().map(arg))
                    .chain([arg(&mut scale_min), arg(&mut scale_step)])
                    .collect::<Vec<_>>();
                // SAFETY: quantizes disjoint [offset..offset+count] slice of inv_norm_scales.
                unsafe {
                    launch_1d(
                        &index.runtime,
                        &index.runtime.refine.inv_norms_quantize,
                        count,
                        &mut args,
                    )?;
                }
            }
            stream.synchronize()?;
            (scale_min, scale_step)
        };

        Ok(Self {
            block_directory,
            doc_offsets,
            refs,
            inv_norm_scales,
            reordered_weights,
            scale_min,
            scale_step,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.block_directory.num_bytes()
            + self.doc_offsets.num_bytes()
            + self.refs.num_bytes()
            + self.inv_norm_scales.num_bytes()
            + self.reordered_weights.num_bytes()
    }

    #[cfg(feature = "native-python")]
    pub(super) fn sample_inv_norms(index: &CudaIndex) -> Result<Vec<f32>> {
        if index.metadata.cap_codec.is_some() {
            return Ok(Vec::new());
        }
        let stream = &index.runtime.compute_stream;
        let host_pids = if index.pids.is_empty() {
            return Ok(Vec::new());
        } else {
            index.pids.to_host_vec(stream)?
        };
        let slot_of = |row: usize| -> Option<usize> {
            let pid = decode_pid(&host_pids[row * 4..(row + 1) * 4]);
            if pid < 0 {
                return None;
            }
            match &index.document_ids {
                DocumentIds::Dense(count) => {
                    let slot = usize::try_from(pid).ok()?;
                    (slot < *count as usize).then_some(slot)
                },
                DocumentIds::Sparse(ids) => ids.binary_search(&pid).ok(),
            }
        };
        let layout = HostPostingLayout::build(
            &index.local_cell_sizes,
            index.documents.count as usize,
            slot_of,
        )?;
        if layout.refs.is_empty() {
            return Ok(Vec::new());
        }
        let host_weights = index.weights.to_host_vec(stream)?;
        let reordered = reorder_weights(&host_weights, index.metadata.nbits)?;
        let flat_dir: Vec<u32> = layout
            .block_directory
            .iter()
            .flat_map(|pair| *pair)
            .collect();
        let block_directory = DeviceBuffer::from_host(stream, &flat_dir)?;
        let refs = DeviceBuffer::from_host(stream, &layout.refs)?;
        let reordered_weights = DeviceBuffer::from_host(stream, &reordered)?;
        sample_device_inv_norms(
            index,
            &reordered_weights,
            &block_directory,
            &refs,
            layout.refs.len(),
        )
    }
}

fn sample_device_inv_norms(
    index: &CudaIndex,
    reordered_weights: &DeviceBuffer<f32>,
    block_directory: &DeviceBuffer<u32>,
    refs: &DeviceBuffer<u32>,
    total_refs: usize,
) -> Result<Vec<f32>> {
    let stream = &index.runtime.compute_stream;
    let dim = u32::try_from(index.metadata.dim)?;
    let packed_dim = u32::try_from(index.metadata.dim / (8 / usize::from(index.metadata.nbits)))?;
    let indices = sample_ref_indices(total_refs);
    let sample_count = u32::try_from(indices.len())?;
    let dev_indices = DeviceBuffer::from_host(stream, &indices)?;
    let dev_sample = DeviceBuffer::<f32>::zeroed(stream, indices.len())?;
    let mut ptrs = [
        index.centroids.centroids.cu_deviceptr(),
        index.residuals.cu_deviceptr(),
        reordered_weights.cu_deviceptr(),
        block_directory.cu_deviceptr(),
        refs.cu_deviceptr(),
        dev_indices.cu_deviceptr(),
        dev_sample.cu_deviceptr(),
    ];
    let mut vals = [sample_count, dim, packed_dim];
    let mut args = ptrs
        .iter_mut()
        .map(arg)
        .chain(vals.iter_mut().map(arg))
        .collect::<Vec<_>>();
    // SAFETY: all device buffers are live on this stream and cover sample_count entries.
    unsafe {
        launch_1d(
            &index.runtime,
            &index.runtime.refine.inv_norms_sample,
            indices.len(),
            &mut args,
        )?;
    }
    Ok(dev_sample.to_host_vec(stream)?)
}

/// Scratch buffers for Stage-2 packed refinement (batched or single-query).
pub(super) struct RefineWorkspace {
    pub(super) candidate_slots: DeviceBuffer<u32>,
    pub(super) token_maxima: DeviceBuffer<f32>,
    pub(super) keys_in: DeviceBuffer<i64>,
    pub(super) sort_first: DeviceBuffer<i64>,
    pub(super) sort_second: DeviceBuffer<i64>,
    pub(super) tiled_totals: Option<DeviceBuffer<f32>>,
    pub(super) tiled_counts: Option<DeviceBuffer<u32>>,
    pub(super) refine_depth: u32,
    pub(super) k: u32,
}

impl RefineWorkspace {
    pub(super) fn new(
        stream: &Arc<Stream>,
        refine_depth: usize,
        k: usize,
        maxima_tokens: usize,
        batch: usize,
        tiled: bool,
    ) -> Result<Self> {
        let depth = u32::try_from(refine_depth)?;
        let keep = u32::try_from(k.min(refine_depth))?;
        let runs = Runs {
            count: depth.div_ceil(TILE),
            width: keep.min(TILE),
        };
        let [first, second] = runs.capacity(keep, 1)?;
        let slots_len = refine_depth
            .checked_mul(batch)
            .context("Refine slots buffer overflow")?;
        let maxima_len = slots_len
            .checked_mul(maxima_tokens)
            .context("Refine maxima buffer overflow")?;
        // SAFETY: every element is initialized by the Stage-2 kernels before readback.
        unsafe {
            Ok(Self {
                candidate_slots: DeviceBuffer::uninitialized_async(stream, slots_len)?,
                token_maxima: DeviceBuffer::uninitialized_async(stream, maxima_len)?,
                keys_in: DeviceBuffer::uninitialized_async(stream, refine_depth)?,
                sort_first: DeviceBuffer::uninitialized_async(stream, first)?,
                sort_second: DeviceBuffer::uninitialized_async(stream, second)?,
                tiled_totals: if tiled {
                    Some(DeviceBuffer::uninitialized_async(stream, refine_depth)?)
                } else {
                    None
                },
                tiled_counts: if tiled {
                    Some(DeviceBuffer::uninitialized_async(stream, refine_depth)?)
                } else {
                    None
                },
                refine_depth: depth,
                k: keep,
            })
        }
    }

    pub(super) fn required_bytes(
        refine_depth: usize,
        k: usize,
        maxima_tokens: usize,
        batch: usize,
        tiled: bool,
    ) -> Result<usize> {
        let depth = u32::try_from(refine_depth)?;
        let keep = u32::try_from(k.min(refine_depth))?;
        let runs = Runs {
            count: depth.div_ceil(TILE),
            width: keep.min(TILE),
        };
        let [first, second] = runs.capacity(keep, 1)?;
        let slots_len = refine_depth.saturating_mul(batch);
        let mut bytes = slots_len
            .saturating_mul(4)
            .saturating_add(slots_len.saturating_mul(maxima_tokens).saturating_mul(4))
            .saturating_add(refine_depth.saturating_mul(8))
            .saturating_add(first.saturating_add(second).saturating_mul(8));
        if tiled {
            bytes = bytes.saturating_add(refine_depth.saturating_mul(8));
        }
        Ok(bytes)
    }

    pub(super) fn sort_keys(&self, runtime: &CudaRuntime) -> Result<&DeviceBuffer<i64>> {
        let stream = &runtime.compute_stream;
        let limit = runtime.context.launch_limits()?.max_grid_dim().0;
        let mut runs = Runs {
            count: self.refine_depth.div_ceil(TILE),
            width: self.k.min(TILE),
        };
        ensure!(runs.count <= limit, "Refine sort exceeds CUDA grid limits");
        let mut input = self.keys_in.cu_deviceptr();
        let mut output = self.sort_first.cu_deviceptr();
        let mut count = self.refine_depth;
        let mut keep = runs.width;
        let mut args = [
            arg(&mut input),
            arg(&mut output),
            arg(&mut count),
            arg(&mut keep),
        ];
        // SAFETY: keys_in holds `refine_depth` sortable i64 keys on this stream.
        unsafe {
            launch_kernel_on_stream(
                &runtime.refine.sort_tiles,
                (runs.count, 1, 1),
                (TILE, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Sorting Stage-2 refined candidate tiles")?;
        let mut active = &self.sort_first;
        let mut scratch = &self.sort_second;
        while runs.count > 1 {
            let next = runs.next(self.k);
            runtime
                .selection
                .merge_runs(stream, active, scratch, 1, runs, next, limit)?;
            std::mem::swap(&mut active, &mut scratch);
            runs = next;
        }
        Ok(active)
    }
}

impl CudaIndex {
    pub(super) fn select_refine_slots_ptr(
        &self,
        ranked: &DeviceBuffer<i64>,
        deleted: &DeviceBuffer<i64>,
        out_slots_ptr: u64,
        stage1_candidates: u32,
        refine_depth: u32,
    ) -> Result<()> {
        let mut ranked_ptr = ranked.cu_deviceptr();
        let mut ids_ptr = self.documents.pointer();
        let mut deleted_ptr = deleted.cu_deviceptr();
        let mut out_ptr = out_slots_ptr;
        let mut stage1 = stage1_candidates;
        let mut deleted_count = deleted.len() as u64;
        let mut depth = refine_depth;
        let mut args = [
            arg(&mut ranked_ptr),
            arg(&mut ids_ptr),
            arg(&mut deleted_ptr),
            arg(&mut out_ptr),
            arg(&mut stage1),
            arg(&mut deleted_count),
            arg(&mut depth),
        ];
        // SAFETY: ranked holds stage1_candidates sorted keys; deleted is sorted on this stream.
        unsafe {
            launch_kernel_on_stream(
                &self.runtime.refine.select_slots,
                (1, 1, 1),
                (1, 1, 1),
                0,
                &self.runtime.compute_stream,
                &mut args,
            )
        }
        .context("Selecting live Stage-2 candidate slots")
    }

    pub(super) fn select_refine_slots(
        &self,
        ranked: &DeviceBuffer<i64>,
        deleted: &DeviceBuffer<i64>,
        out_slots: &DeviceBuffer<u32>,
        stage1_candidates: u32,
        refine_depth: u32,
    ) -> Result<()> {
        self.select_refine_slots_ptr(
            ranked,
            deleted,
            out_slots.cu_deviceptr(),
            stage1_candidates,
            refine_depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_refine_maxima(
        &self,
        map: &CudaPostingMap,
        dense_ptr: u64,
        lut_ptr: u64,
        query_alphas_ptr: u64,
        mask_ptr: u64,
        candidate_slots_ptr: u64,
        token_maxima_ptr: u64,
        tokens: usize,
        refine_depth: usize,
        num_queries: usize,
    ) -> Result<()> {
        if tokens == 0 || refine_depth == 0 || num_queries == 0 {
            return Ok(());
        }
        let (function, max_token_tile) = self
            .runtime
            .refine
            .refine_kernel(self.metadata.nbits, self.metadata.dim)?;
        let packed_dim = self.metadata.dim / (8 / usize::from(self.metadata.nbits));
        let grid_y = u32::try_from(refine_depth)?.div_ceil(CANDS_PER_BLOCK);
        // For tiny single-query launches where tiling would under-fill SMs,
        // dispatch 1 token per block so all SMs run in parallel; otherwise tile
        // across `max_token_tile` tokens to cut residual DRAM reads 4x-8x.
        let (token_tile, fourth_u32) = if max_token_tile > 1 {
            let single_blocks = num_queries
                .saturating_mul(tokens)
                .saturating_mul(grid_y as usize);
            let step = if num_queries == 1 && single_blocks <= self.runtime.sm_count as usize * 2 {
                1usize
            } else {
                max_token_tile
            };
            (step, u32::try_from(step)?)
        } else {
            (1usize, u32::try_from(packed_dim)?)
        };
        let (
            cap_scales_ptr,
            centroid_alphas_ptr,
            q_alphas_ptr,
            mut scale_min,
            mut scale_step,
            mut alpha_min,
            mut alpha_step,
        ) = if let Some(cfg) = self.metadata.cap_codec {
            (
                self.cap_scales
                    .as_ref()
                    .map_or(0, DeviceBuffer::cu_deviceptr),
                self.centroid_alphas
                    .as_ref()
                    .map_or(0, DeviceBuffer::cu_deviceptr),
                query_alphas_ptr,
                cfg.scale_min,
                cfg.scale_step(),
                cfg.alpha_min,
                cfg.alpha_step(),
            )
        } else {
            (0, 0, 0, map.scale_min, map.scale_step, 0.0f32, 0.0f32)
        };
        let mut ptrs = [
            self.residuals.cu_deviceptr(),
            map.block_directory.cu_deviceptr(),
            map.doc_offsets.cu_deviceptr(),
            map.refs.cu_deviceptr(),
            map.inv_norm_scales.cu_deviceptr(),
            cap_scales_ptr,
            centroid_alphas_ptr,
            q_alphas_ptr,
            dense_ptr,
            lut_ptr,
            mask_ptr,
            candidate_slots_ptr,
            token_maxima_ptr,
        ];
        let mut u32s = [
            u32::try_from(tokens)?,
            u32::try_from(refine_depth)?,
            u32::try_from(self.metadata.num_centroids)?,
            fourth_u32,
        ];
        let mut args = ptrs
            .iter_mut()
            .map(arg)
            .chain(u32s.iter_mut().map(arg))
            .chain([
                arg(&mut scale_min),
                arg(&mut scale_step),
                arg(&mut alpha_min),
                arg(&mut alpha_step),
            ])
            .collect::<Vec<_>>();
        let grid_x = u32::try_from(tokens.div_ceil(token_tile))?;
        let grid_z = u32::try_from(num_queries)?;
        // SAFETY: all buffers belong to this snapshot/stream and satisfy kernel bounds.
        unsafe {
            launch_kernel_on_stream(
                function,
                (grid_x, grid_y, grid_z),
                (REFINE_LANES, 1, 1),
                0,
                &self.runtime.compute_stream,
                &mut args,
            )
        }
        .context("Launching Stage-2 packed exact refinement kernel")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine_batch(
        &self,
        map: &CudaPostingMap,
        refine_ws: &RefineWorkspace,
        dense_ptr: u64,
        lut_ptr: u64,
        query_alphas_ptr: u64,
        mask_ptr: u64,
        tokens: usize,
        num_queries: usize,
        output: &DeviceBuffer<i64>,
    ) -> Result<()> {
        let depth = refine_ws.refine_depth;
        self.launch_refine_maxima(
            map,
            dense_ptr,
            lut_ptr,
            query_alphas_ptr,
            mask_ptr,
            refine_ws.candidate_slots.cu_deviceptr(),
            refine_ws.token_maxima.cu_deviceptr(),
            tokens,
            depth as usize,
            num_queries,
        )?;
        if depth <= TILE {
            let mut maxima_ptr = refine_ws.token_maxima.cu_deviceptr();
            let mut mask = mask_ptr;
            let mut slots_ptr = refine_ws.candidate_slots.cu_deviceptr();
            let mut ids_ptr = self.documents.pointer();
            let mut out_ptr = output.cu_deviceptr();
            let mut depth_u32 = depth;
            let mut tokens_u32 = u32::try_from(tokens)?;
            let mut k_u32 = refine_ws.k;
            let mut args = [
                arg(&mut maxima_ptr),
                arg(&mut mask),
                arg(&mut slots_ptr),
                arg(&mut ids_ptr),
                arg(&mut out_ptr),
                arg(&mut depth_u32),
                arg(&mut tokens_u32),
                arg(&mut k_u32),
            ];
            // SAFETY: candidate_slots and token_maxima cover all num_queries on this stream.
            unsafe {
                launch_kernel_on_stream(
                    &self.runtime.refine.epilogue_fused,
                    (u32::try_from(num_queries)?, 1, 1),
                    (TILE, 1, 1),
                    0,
                    &self.runtime.compute_stream,
                    &mut args,
                )
            }
            .context("Running fused Stage-2 refinement epilogue")
        } else {
            let depth_usize = depth as usize;
            let k_usize = refine_ws.k as usize;
            for q in 0..num_queries {
                let mut maxima_ptr = refine_ws.token_maxima.cu_deviceptr()
                    + (q * tokens * depth_usize * size_of::<f32>()) as u64;
                let mut mask = mask_ptr + (q * tokens) as u64;
                let mut slots_ptr = refine_ws.candidate_slots.cu_deviceptr()
                    + (q * depth_usize * size_of::<u32>()) as u64;
                let mut keys_ptr = refine_ws.keys_in.cu_deviceptr();
                let mut depth_u32 = depth;
                let mut tokens_u32 = u32::try_from(tokens)?;
                let mut args = [
                    arg(&mut maxima_ptr),
                    arg(&mut mask),
                    arg(&mut slots_ptr),
                    arg(&mut keys_ptr),
                    arg(&mut depth_u32),
                    arg(&mut tokens_u32),
                ];
                // SAFETY: token_maxima and candidate_slots were initialized on this stream.
                unsafe {
                    launch_1d(
                        &self.runtime,
                        &self.runtime.refine.reduce_maxima,
                        depth_usize,
                        &mut args,
                    )?;
                }
                let sorted = refine_ws.sort_keys(&self.runtime)?;
                let result = output.slice(q * k_usize * 2..(q + 1) * k_usize * 2)?;
                // SAFETY: tombstones were already filtered when populating candidate_slots.
                unsafe {
                    self.runtime.write_ranked_results(
                        sorted,
                        self.documents.pointer(),
                        None,
                        result.cu_deviceptr(),
                        refine_ws.k,
                        refine_ws.k,
                    )?;
                }
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine_query_tiled(
        &self,
        map: &CudaPostingMap,
        refine_ws: &RefineWorkspace,
        token_ws: &super::search::TokenWorkspace,
        queries: QueryInput<'_>,
        query_index: usize,
        tokens: usize,
        ranked: &DeviceBuffer<i64>,
        deleted: &DeviceBuffer<i64>,
        stage1_candidates: u32,
        output_ptr: u64,
    ) -> Result<()> {
        let depth = refine_ws.refine_depth;
        self.select_refine_slots(
            ranked,
            deleted,
            &refine_ws.candidate_slots,
            stage1_candidates,
            depth,
        )?;
        let dim = self.metadata.dim;
        let centroids = u32::try_from(self.metadata.num_centroids)?;
        let limits = self.runtime.context.launch_limits()?.max_grid_dim();
        let dense_fn = self.runtime.dense.get(DenseKernel::Tile32x64);
        let totals = refine_ws
            .tiled_totals
            .as_ref()
            .context("Missing tiled Stage-2 totals buffer")?;
        let counts = refine_ws
            .tiled_counts
            .as_ref()
            .context("Missing tiled Stage-2 counts buffer")?;

        for start in (0..tokens).step_by(token_ws.tile) {
            let count = token_ws.tile.min(tokens - start);
            let offset = (query_index * tokens + start) * dim;
            let len = count * dim;
            let device_q = queries.on_device(
                &self.runtime,
                offset..offset + len,
                Some(&token_ws.ranges.query_upload),
            )?;
            let count_u32 = u32::try_from(count)?;
            self.runtime.query.mask(
                &self.runtime.compute_stream,
                &device_q,
                count_u32,
                u32::try_from(dim)?,
                &token_ws.ranges.selection.mask,
            )?;
            let dense_grid = DenseKernel::Tile32x64.grid(count_u32, centroids, limits)?;
            // SAFETY: selection.dense holds at least tile * num_centroids floats on this stream.
            unsafe {
                launch_dense(
                    dense_fn,
                    &self.runtime.compute_stream,
                    dense_grid,
                    device_q.cu_deviceptr(),
                    self.centroids.centroids.cu_deviceptr(),
                    token_ws.ranges.selection.dense.cu_deviceptr(),
                    count_u32,
                    centroids,
                    u32::try_from(dim)?,
                )?;
            }
            self.enqueue_query_lut(&device_q, &token_ws.lut, 0, len, token_ws.cap_scratch())?;
            self.launch_refine_maxima(
                map,
                token_ws.ranges.selection.dense.cu_deviceptr(),
                token_ws.lut.cu_deviceptr(),
                token_ws.cap_alpha_ptr(),
                token_ws.ranges.selection.mask.cu_deviceptr(),
                refine_ws.candidate_slots.cu_deviceptr(),
                refine_ws.token_maxima.cu_deviceptr(),
                count,
                depth as usize,
                1,
            )?;
            let mut maxima_ptr = refine_ws.token_maxima.cu_deviceptr();
            let mut mask_ptr = token_ws.ranges.selection.mask.cu_deviceptr();
            let mut totals_ptr = totals.cu_deviceptr();
            let mut counts_ptr = counts.cu_deviceptr();
            let mut depth_u32 = depth;
            let mut tile_u32 = count_u32;
            let mut reset = u32::from(start == 0);
            let mut args = [
                arg(&mut maxima_ptr),
                arg(&mut mask_ptr),
                arg(&mut totals_ptr),
                arg(&mut counts_ptr),
                arg(&mut depth_u32),
                arg(&mut tile_u32),
                arg(&mut reset),
            ];
            // SAFETY: accumulates finite tile maxima into totals/counts for depth candidates.
            unsafe {
                launch_1d(
                    &self.runtime,
                    &self.runtime.refine.accumulate_tile,
                    depth as usize,
                    &mut args,
                )?;
            }
        }
        let mut totals_ptr = totals.cu_deviceptr();
        let mut counts_ptr = counts.cu_deviceptr();
        let mut slots_ptr = refine_ws.candidate_slots.cu_deviceptr();
        let mut keys_ptr = refine_ws.keys_in.cu_deviceptr();
        let mut depth_u32 = depth;
        let mut args = [
            arg(&mut totals_ptr),
            arg(&mut counts_ptr),
            arg(&mut slots_ptr),
            arg(&mut keys_ptr),
            arg(&mut depth_u32),
        ];
        // SAFETY: packs accumulated totals into sortable i64 keys.
        unsafe {
            launch_1d(
                &self.runtime,
                &self.runtime.refine.pack_keys,
                depth as usize,
                &mut args,
            )?;
        }
        let sorted = refine_ws.sort_keys(&self.runtime)?;
        // SAFETY: tombstones were filtered before Stage-2 refinement.
        unsafe {
            self.runtime.write_ranked_results(
                sorted,
                self.documents.pointer(),
                None,
                output_ptr,
                refine_ws.k,
                refine_ws.k,
            )
        }
    }

    /// Compute this shard's `[num_cands * tokens]` exact packed token maxima and
    /// active token mask for sharded Stage-2 refinement.
    #[cfg(feature = "native-python")]
    pub(super) fn refine_shard_token_maxima(
        &self,
        query: QueryInput<'_>,
        query_span: std::ops::Range<usize>,
        tokens: usize,
        candidate_slots: &[u32],
    ) -> Result<(DeviceBuffer<f32>, DeviceBuffer<u8>)> {
        let map = self.posting_map()?;
        let stream = &self.runtime.compute_stream;
        let num_cands = candidate_slots.len();
        let dim = self.metadata.dim;
        let centroids = u32::try_from(self.metadata.num_centroids)?;
        let tokens_u32 = u32::try_from(tokens)?;
        let limits = self.runtime.context.launch_limits()?.max_grid_dim();

        let device_q = query.on_device(&self.runtime, query_span, None)?;
        let mask = DeviceBuffer::<u8>::zeroed(stream, tokens)?;
        self.runtime
            .query
            .mask(stream, &device_q, tokens_u32, u32::try_from(dim)?, &mask)?;
        let dense = DeviceBuffer::<f32>::zeroed(stream, tokens * self.metadata.num_centroids)?;
        let dense_grid = DenseKernel::Tile32x64.grid(tokens_u32, centroids, limits)?;
        // SAFETY: device_q, centroids, and dense are sized for [tokens, dim] x [centroids, dim].
        unsafe {
            launch_dense(
                self.runtime.dense.get(DenseKernel::Tile32x64),
                stream,
                dense_grid,
                device_q.cu_deviceptr(),
                self.centroids.centroids.cu_deviceptr(),
                dense.cu_deviceptr(),
                tokens_u32,
                centroids,
                u32::try_from(dim)?,
            )?;
        }
        let lut_len = tokens * self.lut_floats_per_token();
        let lut = DeviceBuffer::<f32>::zeroed(stream, lut_len)?;
        let (cap_tan, cap_alpha) = if self.metadata.cap_codec.is_some() {
            (
                Some(DeviceBuffer::<f32>::zeroed(stream, tokens * dim)?),
                Some(DeviceBuffer::<f32>::zeroed(stream, tokens)?),
            )
        } else {
            (None, None)
        };
        self.enqueue_query_lut(
            &device_q,
            &lut,
            0,
            tokens * dim,
            cap_tan.as_ref().zip(cap_alpha.as_ref()),
        )?;
        let dev_slots = DeviceBuffer::from_host(stream, candidate_slots)?;
        let maxima = DeviceBuffer::<f32>::zeroed(stream, num_cands * tokens)?;
        self.launch_refine_maxima(
            &map,
            dense.cu_deviceptr(),
            lut.cu_deviceptr(),
            cap_alpha.as_ref().map_or(0, DeviceBuffer::cu_deviceptr),
            mask.cu_deviceptr(),
            dev_slots.cu_deviceptr(),
            maxima.cu_deviceptr(),
            tokens,
            num_cands,
            1,
        )?;
        Ok((maxima, mask))
    }

    #[cfg(feature = "native-python")]
    pub(super) fn combine_refine_maxima(
        &self,
        dst: &DeviceBuffer<f32>,
        src: &DeviceBuffer<f32>,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let mut dst_ptr = dst.cu_deviceptr();
        let mut src_ptr = src.cu_deviceptr();
        let mut count = u64::try_from(len)?;
        let mut args = [arg(&mut dst_ptr), arg(&mut src_ptr), arg(&mut count)];
        // SAFETY: both buffers have at least `len` floats on this stream.
        unsafe {
            launch_1d(
                &self.runtime,
                &self.runtime.refine.combine_maxima,
                len,
                &mut args,
            )
        }
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

unsafe fn launch_1d(
    runtime: &CudaRuntime,
    function: &Function,
    len: usize,
    args: &mut [*mut c_void],
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let grid = u32::try_from(len.div_ceil(LANES as usize))?;
    ensure!(
        grid <= runtime.context.launch_limits()?.max_grid_dim().0,
        "CUDA Stage-2 launch exceeds grid limits"
    );
    unsafe {
        launch_kernel_on_stream(
            function,
            (grid, 1, 1),
            (LANES, 1, 1),
            0,
            &runtime.compute_stream,
            args,
        )
    }
    .context("Launching CUDA Stage-2 refinement kernel")
}
