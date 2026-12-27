//! Bounded CUDA assignment over FP16 Tensor Core tiles.

use super::runtime::load_packed_module;
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, CudaStream, DeviceBuffer, Function, Module};
use half::{f16, slice::HalfFloatSliceExt};
use std::ffi::c_void;
use std::sync::Arc;

const QUERY_TILE: u32 = 16;
const CENTROID_TILE: u32 = 64;
const TILE_THREADS: u32 = 256;
const REDUCE_THREADS: u32 = 128;
const REDUCE_ROWS: u32 = REDUCE_THREADS / 32;
pub(super) const DEFAULT_SCRATCH_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct AssignmentKernels {
    pub tiles: Function,
    pub reduce: Function,
}

impl AssignmentKernels {
    pub fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            tiles: module.load_function("xtr_assign_centroid_tiles")?,
            reduce: module.load_function("xtr_assign_centroid_finish")?,
        })
    }
}

pub(super) struct AssignmentLayout {
    pub dim: u32,
    pub centroid_count: u32,
    tiles: u32,
    rows_per_window: usize,
}

#[derive(Default)]
pub(super) struct AssignmentBuffers {
    pub embeddings: u64,
    pub centroids: u64,
    pub candidates: u64,
    pub output: u64,
    pub row_norms: u64,
    pub center_norms: u64,
    pub scores: u64,
}

impl AssignmentLayout {
    pub fn new(
        dim: usize,
        centroid_count: usize,
        limits: (u32, u32, u32),
        scratch_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            dim > 0 && centroid_count > 0,
            "Invalid CUDA assignment codebook"
        );
        let dim = u32::try_from(dim)?;
        let centroid_count = u32::try_from(centroid_count)?;
        let tiles = centroid_count.div_ceil(CENTROID_TILE);
        ensure!(
            tiles <= limits.1,
            "CUDA assignment centroid tiles exceed grid capacity"
        );
        let bytes_per_row = (tiles as usize)
            .checked_mul(size_of::<u64>())
            .context("Assignment scratch overflow")?;
        let grid_rows = limits.0.saturating_mul(REDUCE_ROWS) as usize;
        let rows_per_window = (scratch_bytes / bytes_per_row).min(grid_rows);
        ensure!(
            rows_per_window > 0,
            "CUDA assignment scratch is too small for one row"
        );
        Ok(Self {
            dim,
            centroid_count,
            tiles,
            rows_per_window,
        })
    }

    pub fn scratch_entries(&self, rows: usize) -> usize {
        rows.min(self.rows_per_window) * self.tiles as usize
    }

    /// The caller validates contiguous FP16 embeddings and centroids, a
    /// scratch allocation of at least `scratch_entries(rows)` eight-byte
    /// records, and an output span of `rows` i64 values on this context.
    pub unsafe fn run(
        &self,
        kernels: &AssignmentKernels,
        stream: &CudaStream,
        buffers: AssignmentBuffers,
        rows: usize,
    ) -> Result<()> {
        for start in (0..rows).step_by(self.rows_per_window) {
            let mut rows = u32::try_from((rows - start).min(self.rows_per_window))?;
            let mut dim = self.dim;
            let mut count = self.centroid_count;
            let mut tiles = self.tiles;
            let input_offset = u64::try_from(start)?
                .checked_mul(u64::from(dim) * 2)
                .context("Assignment embedding offset overflow")?;
            let output_offset = u64::try_from(start)?
                .checked_mul(8)
                .context("Assignment output offset overflow")?;
            let mut embeddings = buffers
                .embeddings
                .checked_add(input_offset)
                .context("Assignment pointer overflow")?;
            let mut centroids = buffers.centroids;
            let mut candidates = buffers.candidates;
            let mut output = buffers
                .output
                .checked_add(output_offset)
                .context("Assignment pointer overflow")?;
            let mut row_norms = if buffers.row_norms == 0 {
                0
            } else {
                buffers
                    .row_norms
                    .checked_add(
                        u64::try_from(start)?
                            .checked_mul(2)
                            .context("Norm offset overflow")?,
                    )
                    .context("Norm pointer overflow")?
            };
            let mut center_norms = buffers.center_norms;
            let mut scores = if buffers.scores == 0 {
                0
            } else {
                buffers
                    .scores
                    .checked_add(
                        u64::try_from(start)?
                            .checked_mul(4)
                            .context("Score offset overflow")?,
                    )
                    .context("Score pointer overflow")?
            };
            let mut build_args = [
                std::ptr::from_mut(&mut embeddings).cast::<c_void>(),
                std::ptr::from_mut(&mut centroids).cast(),
                std::ptr::from_mut(&mut candidates).cast(),
                std::ptr::from_mut(&mut rows).cast(),
                std::ptr::from_mut(&mut dim).cast(),
                std::ptr::from_mut(&mut count).cast(),
                std::ptr::from_mut(&mut tiles).cast(),
                std::ptr::from_mut(&mut row_norms).cast(),
                std::ptr::from_mut(&mut center_norms).cast(),
            ];
            unsafe {
                launch_kernel_on_stream(
                    &kernels.tiles,
                    (rows.div_ceil(QUERY_TILE), tiles, 1),
                    (TILE_THREADS, 1, 1),
                    0,
                    stream,
                    &mut build_args,
                )
            }
            .context("Launching native CUDA centroid tile assignment")?;
            let mut finish_args = [
                std::ptr::from_mut(&mut candidates).cast::<c_void>(),
                std::ptr::from_mut(&mut output).cast(),
                std::ptr::from_mut(&mut scores).cast(),
                std::ptr::from_mut(&mut rows).cast(),
                std::ptr::from_mut(&mut tiles).cast(),
            ];
            unsafe {
                launch_kernel_on_stream(
                    &kernels.reduce,
                    (rows.div_ceil(REDUCE_ROWS), 1, 1),
                    (REDUCE_THREADS, 1, 1),
                    0,
                    stream,
                    &mut finish_args,
                )
            }
            .context("Reducing native CUDA centroid tile winners")?;
        }
        Ok(())
    }
}

/// Keeps the FP16 codebook resident and returns one centroid ID per input row.
pub struct CudaCentroidAssigner {
    compute: Arc<CudaStream>,
    copy: Arc<CudaStream>,
    centroids: Arc<DeviceBuffer<u16>>,
    kernels: AssignmentKernels,
    layout: AssignmentLayout,
}

impl CudaCentroidAssigner {
    pub fn new(ordinal: usize, dim: usize, centroids: &[f16]) -> Result<Self> {
        Self::with_budget(ordinal, dim, centroids, DEFAULT_SCRATCH_BYTES)
    }

    fn with_budget(
        ordinal: usize,
        dim: usize,
        centroids: &[f16],
        scratch_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            dim > 0 && !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid CUDA assignment codebook"
        );
        let (context, module) = load_packed_module(ordinal)?;
        let layout = AssignmentLayout::new(
            dim,
            centroids.len() / dim,
            context.launch_limits()?.max_grid_dim(),
            scratch_bytes,
        )?;
        let kernels = AssignmentKernels::load(&module)?;
        let compute = context.new_stream()?;
        let copy = context.new_stream()?;
        let centroids = Arc::new(DeviceBuffer::from_host(
            &compute,
            centroids.reinterpret_cast(),
        )?);
        Ok(Self {
            compute,
            copy,
            centroids,
            kernels,
            layout,
        })
    }

    pub fn assign(&mut self, embeddings: &[f16]) -> Result<Vec<i64>> {
        ensure!(
            embeddings.len() % self.layout.dim as usize == 0,
            "Invalid CUDA assignment embedding layout"
        );
        if embeddings.is_empty() {
            return Ok(Vec::new());
        }
        let rows = embeddings.len() / self.layout.dim as usize;
        let input = DeviceBuffer::<u16>::from_host(&self.compute, embeddings.reinterpret_cast())?;
        let scratch =
            DeviceBuffer::<u64>::zeroed(&self.compute, self.layout.scratch_entries(rows))?;
        let result = DeviceBuffer::<i64>::zeroed(&self.compute, rows)?;
        let buffers = AssignmentBuffers {
            embeddings: input.cu_deviceptr(),
            centroids: self.centroids.cu_deviceptr(),
            candidates: scratch.cu_deviceptr(),
            output: result.cu_deviceptr(),
            ..AssignmentBuffers::default()
        };
        let codes = (|| -> Result<Vec<i64>> {
            // SAFETY: this method supplies private and initialized inputs and
            // allocates the scratch and result for the validated row count.
            unsafe { self.layout.run(&self.kernels, &self.compute, buffers, rows) }?;
            self.copy.wait(&self.compute.record_event(None)?)?;
            Ok(result.to_host_vec(&self.copy)?)
        })();
        if codes.is_err()
            && self
                .compute
                .synchronize()
                .and_then(|_| self.copy.synchronize())
                .is_err()
        {
            std::mem::forget((
                input,
                scratch,
                result,
                self.centroids.clone(),
                self.compute.clone(),
                self.copy.clone(),
                self.kernels.tiles.clone(),
                self.kernels.reduce.clone(),
            ));
        }
        codes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::assignment::CpuCentroidAssigner;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn native_assignment_matches_cpu_with_partial_tiles_and_small_windows() -> Result<()> {
        for dim in [3, 96, 128, 136] {
            let mut centers: Vec<_> = (0..133 * dim)
                .map(|i| f16::from_f32(((i * 13 + i / 7) % 121) as f32 * 0.015625 - 1.0))
                .collect();
            // The identical centroid straddles the first and last tiles.
            centers.copy_within(0..dim, 132 * dim);
            let mut rows = centers[..dim].to_vec();
            rows.extend(
                (0..30 * dim)
                    .map(|i| f16::from_f32(((i * 17 + i / 11) % 127) as f32 * 0.015625 - 1.0)),
            );
            let cpu = CpuCentroidAssigner::new(dim, &centers, 2)?;
            let expected = cpu.assign(&rows)?;
            let mut gpu = CudaCentroidAssigner::with_budget(0, dim, &centers, 3 * 8 * 5)?;
            assert_eq!(gpu.layout.rows_per_window, 5);
            assert_eq!(gpu.assign(&rows)?, expected);
            assert!(gpu.assign(&rows[..dim - 1]).is_err());
            assert!(gpu.assign(&[])?.is_empty());
        }

        let centers: Vec<_> = [1.0, 0.0001220703125, -2.0, 1.0, 0.000244140625, -2.0]
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let mut gpu = CudaCentroidAssigner::new(0, 3, &centers)?;
        assert_eq!(gpu.assign(&[f16::ONE; 3])?, [0]);
        Ok(())
    }
}
