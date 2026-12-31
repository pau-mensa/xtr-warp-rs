//! First fused packed-residual scoring backend, using posting-range tiles.

use super::CudaRuntime;
use crate::backend::cpu::residual::reverse_lut_codes;
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, DeviceCopy, Function, Module};
use std::{ffi::c_void, mem::size_of, sync::Arc};

const TILE_ROWS: usize = 256;

/// One selected posting range, with its query token's index and centroid score.
#[derive(Clone, Copy, Debug)]
pub struct SelectedCell {
    pub start: usize,
    pub count: usize,
    pub token: usize,
    pub centroid_score: f32,
}

/// GPU-resident immutable packed residual rows, reusable across requests.
pub struct CudaPackedIndex {
    residuals: DeviceBuffer<u8>,
    dim: usize,
    packed_dim: usize,
    nbits: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreKernel {
    Thread,
    Warp,
}

/// Scores in selected cell order. Each cell's contiguous result is specified
/// by its adjacent pair of offsets. Timings are for the isolated scoring launch.
pub struct PackedScores {
    pub scores: Vec<f32>,
    pub offsets: Vec<u64>,
    pub scratch_bytes: usize,
    pub kernel_ms: f32,
}

// Must match cuda-kernels/src/residual.rs. Explicit padding means every byte
// copied to the GPU is initialized, and all fields are valid device scalars.
#[repr(C)]
#[derive(Clone, Copy)]
struct ScoreTile {
    source_row: u64,
    output_row: u64,
    count: u32,
    token: u32,
    centroid_score: f32,
    padding: u32,
}

const _: () = assert!(size_of::<ScoreTile>() == 32);
const _: () = assert!(std::mem::align_of::<ScoreTile>() == 8);
// SAFETY: repr(C), fixed-width scalars and explicit padding give the same
// initialized memory layout on the host and the NVPTX device.
unsafe impl DeviceCopy for ScoreTile {}

pub(super) struct ScoringKernels {
    thread_1bit_d128: Function,
    thread_2bit_d128: Function,
    thread_4bit_d128: Function,
    thread_1bit_generic: Function,
    thread_2bit_generic: Function,
    thread_4bit_generic: Function,
    warp_2bit_d128: Function,
    warp_4bit_d128: Function,
}

impl ScoringKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            thread_1bit_d128: module.load_function("xtr_score_1bit_d128")?,
            thread_2bit_d128: module.load_function("xtr_score_2bit_d128")?,
            thread_4bit_d128: module.load_function("xtr_score_4bit_d128")?,
            thread_1bit_generic: module.load_function("xtr_score_1bit_generic")?,
            thread_2bit_generic: module.load_function("xtr_score_2bit_generic")?,
            thread_4bit_generic: module.load_function("xtr_score_4bit_generic")?,
            warp_2bit_d128: module.load_function("xtr_score_2bit_d128_warp")?,
            warp_4bit_d128: module.load_function("xtr_score_4bit_d128_warp")?,
        })
    }

    fn get(&self, nbits: u8, dim: usize, variant: ScoreKernel) -> Result<&Function> {
        match (nbits, dim, variant) {
            (1, 128, ScoreKernel::Thread) => Ok(&self.thread_1bit_d128),
            (2, 128, ScoreKernel::Thread) => Ok(&self.thread_2bit_d128),
            (4, 128, ScoreKernel::Thread) => Ok(&self.thread_4bit_d128),
            (1, _, ScoreKernel::Thread) => Ok(&self.thread_1bit_generic),
            (2, _, ScoreKernel::Thread) => Ok(&self.thread_2bit_generic),
            (4, _, ScoreKernel::Thread) => Ok(&self.thread_4bit_generic),
            (2, 128, ScoreKernel::Warp) => Ok(&self.warp_2bit_d128),
            (4, 128, ScoreKernel::Warp) => Ok(&self.warp_4bit_d128),
            _ => anyhow::bail!("Warp scoring requires 2- or 4-bit D=128 residuals"),
        }
    }
}

impl CudaRuntime {
    pub fn upload_packed_index(
        &mut self,
        packed: &[u8],
        dim: usize,
        nbits: u8,
    ) -> Result<CudaPackedIndex> {
        ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
        let values_per_byte = 8 / nbits as usize;
        ensure!(
            dim > 0 && dim % values_per_byte == 0,
            "Invalid packed embedding dimension"
        );
        let packed_dim = dim / values_per_byte;
        ensure!(
            packed.len() % packed_dim == 0,
            "Incomplete packed residual row"
        );
        u32::try_from(packed_dim).context("Packed dimension exceeds kernel ABI")?;
        let residuals = DeviceBuffer::from_host(&self.compute_stream, packed)?;
        Ok(CudaPackedIndex {
            residuals,
            dim,
            packed_dim,
            nbits,
        })
    }

    /// Score a batch of selected cells using the same dimension-major raw-code
    /// LUT as the native scalar reference. No per-embedding mapping or expanded
    /// residual/query tensor is constructed.
    pub fn score_cells(
        &mut self,
        index: &CudaPackedIndex,
        queries: &[f32],
        bucket_weights: &[f32],
        cells: &[SelectedCell],
        variant: ScoreKernel,
    ) -> Result<PackedScores> {
        ensure!(
            index.residuals.storage().context().as_ref() == self.context.as_ref(),
            "Packed index belongs to a different CUDA context"
        );
        ensure!(
            queries.len() % index.dim == 0,
            "Invalid flattened query shape"
        );
        ensure!(
            bucket_weights.len() == 1 << index.nbits,
            "Invalid bucket weight count"
        );
        let function = self.scoring.get(index.nbits, index.dim, variant)?;
        let num_tokens = queries.len() / index.dim;
        let rows = index.residuals.len() / index.packed_dim;
        let mut offsets = Vec::with_capacity(cells.len() + 1);
        let mut tiles = Vec::new();
        let mut total = 0usize;
        offsets.push(0);
        for cell in cells {
            ensure!(cell.token < num_tokens, "Selected cell token out of range");
            ensure!(
                cell.start <= rows && cell.count <= rows - cell.start,
                "Selected posting range out of bounds"
            );
            let end = total
                .checked_add(cell.count)
                .context("Score count overflow")?;
            let token = u32::try_from(cell.token).context("Token index exceeds kernel ABI")?;
            for i in (0..cell.count).step_by(TILE_ROWS) {
                tiles.push(ScoreTile {
                    source_row: u64::try_from(cell.start + i)?,
                    output_row: u64::try_from(total + i)?,
                    count: (cell.count - i).min(TILE_ROWS) as u32,
                    token,
                    centroid_score: cell.centroid_score,
                    padding: 0,
                });
            }
            total = end;
            offsets.push(u64::try_from(total)?);
        }
        if tiles.is_empty() {
            return Ok(PackedScores {
                scores: Vec::new(),
                offsets,
                scratch_bytes: 0,
                kernel_ms: 0.0,
            });
        }
        let grid = u32::try_from(tiles.len()).context("Posting tile count exceeds kernel ABI")?;
        ensure!(
            grid <= self.context.launch_limits()?.max_grid_dim().0,
            "Posting tile count exceeds CUDA grid capacity"
        );
        let mut luts = Vec::with_capacity(
            queries
                .len()
                .checked_mul(bucket_weights.len())
                .context("LUT size overflow")?,
        );
        for query in queries.chunks_exact(index.dim) {
            let mut lut: Vec<f32> = query
                .iter()
                .flat_map(|&q| bucket_weights.iter().map(move |&w| q * w))
                .collect();
            reverse_lut_codes(&mut lut, index.nbits);
            luts.extend_from_slice(&lut);
        }
        let scratch_bytes = luts
            .len()
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| bytes.checked_add(tiles.len().checked_mul(size_of::<ScoreTile>())?))
            .and_then(|bytes| bytes.checked_add(total.checked_mul(size_of::<f32>())?))
            .context("Score scratch size overflow")?;
        let luts_dev = DeviceBuffer::from_host(&self.compute_stream, &luts)?;
        let tiles_dev = DeviceBuffer::from_host(&self.compute_stream, &tiles)?;
        let output = DeviceBuffer::<f32>::zeroed(&self.compute_stream, total)?;
        let mut residual_ptr = index.residuals.cu_deviceptr();
        let mut lut_ptr = luts_dev.cu_deviceptr();
        let mut tile_ptr = tiles_dev.cu_deviceptr();
        let mut output_ptr = output.cu_deviceptr();
        let mut packed_dim = index.packed_dim as u32;
        let mut args = [
            std::ptr::from_mut(&mut residual_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut lut_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut tile_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut output_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut packed_dim).cast::<c_void>(),
        ];
        let result = (|| -> Result<PackedScores> {
            let start = self.context.new_event()?;
            let end = self.context.new_event()?;
            start.record(&self.compute_stream)?;
            // SAFETY: all pointers and the packed width match the device ABI.
            // Each block owns a tile of <=256 rows, the validated source range
            // and LUT token are in bounds, and the output segments are disjoint.
            // All allocations and the module remain live through the ordered copy.
            unsafe {
                launch_kernel_on_stream(
                    function,
                    (grid, 1, 1),
                    (TILE_ROWS as u32, 1, 1),
                    0,
                    &self.compute_stream,
                    &mut args,
                )
            }
            .context("Launching fused packed-residual scoring kernel")?;
            end.record(&self.compute_stream)?;
            self.copy_stream.wait(&end)?;
            let scores = output.to_host_vec(&self.copy_stream)?;
            Ok(PackedScores {
                scores,
                offsets,
                scratch_bytes,
                kernel_ms: start.elapsed_ms(&end)?,
            })
        })();
        if result.is_err() && self.compute_stream.synchronize().is_err() {
            // Preserve all device resources if kernel completion is unknown.
            std::mem::forget((
                index.residuals.storage().clone(),
                luts_dev,
                tiles_dev,
                output,
                function.clone(),
                self.compute_stream.clone(),
            ));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::residual::PackedResidualScorer;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn batched_tiles_match_reference() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        for dim in [128, 96, 16] {
            for nbits in [1, 2, 4] {
                let packed_dim = dim * nbits as usize / 8;
                let packed: Vec<u8> = (0..300 * packed_dim)
                    .map(|i| (i * 37 + i / packed_dim) as u8)
                    .collect();
                let index = runtime.upload_packed_index(&packed, dim, nbits)?;
                let queries: Vec<f32> = (0..2 * dim)
                    .map(|i| (i as f32 * 0.17).sin() * 0.1)
                    .collect();
                let weights: Vec<f32> = (0..1 << nbits).map(|i| i as f32 * 0.05 - 0.3).collect();
                let cells = [
                    SelectedCell {
                        start: 5,
                        count: 257,
                        token: 0,
                        centroid_score: 0.25,
                    },
                    SelectedCell {
                        start: 0,
                        count: 0,
                        token: 0,
                        centroid_score: 0.0,
                    },
                    SelectedCell {
                        start: 5,
                        count: 257,
                        token: 1,
                        centroid_score: -0.5,
                    },
                    SelectedCell {
                        start: 297,
                        count: 3,
                        token: 0,
                        centroid_score: 0.1,
                    },
                    SelectedCell {
                        start: 0,
                        count: 1,
                        token: 1,
                        centroid_score: 0.7,
                    },
                ];
                let mut expected = Vec::new();
                for cell in &cells {
                    let query = &queries[cell.token * dim..(cell.token + 1) * dim];
                    let scorer = PackedResidualScorer::new(query, &weights, nbits)?;
                    for row in cell.start..cell.start + cell.count {
                        expected.push(scorer.score(
                            &packed[row * packed_dim..(row + 1) * packed_dim],
                            cell.centroid_score,
                        )?);
                    }
                }
                for variant in [ScoreKernel::Thread, ScoreKernel::Warp] {
                    if (dim != 128 || nbits == 1) && variant == ScoreKernel::Warp {
                        continue;
                    }
                    let out = runtime.score_cells(&index, &queries, &weights, &cells, variant)?;
                    assert_eq!(out.offsets, [0, 257, 257, 514, 517, 518]);
                    assert_eq!(out.scores.len(), expected.len());
                    for (&got, &expected) in out.scores.iter().zip(&expected) {
                        assert!(
                            (got - expected).abs() < 1e-5,
                            "D={dim} nbits={nbits} {variant:?}: got {got}, expected {expected}"
                        );
                    }
                }
                let empty =
                    runtime.score_cells(&index, &queries, &weights, &[], ScoreKernel::Thread)?;
                assert_eq!(empty.offsets, [0]);
                assert!(empty.scores.is_empty());
                let invalid = SelectedCell {
                    start: 299,
                    count: 2,
                    ..cells[0]
                };
                assert!(runtime
                    .score_cells(&index, &queries, &weights, &[invalid], ScoreKernel::Thread)
                    .is_err());
                let invalid = SelectedCell {
                    token: 2,
                    ..cells[0]
                };
                assert!(runtime
                    .score_cells(&index, &queries, &weights, &[invalid], ScoreKernel::Thread)
                    .is_err());
            }
        }
        Ok(())
    }
}
