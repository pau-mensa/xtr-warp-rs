//! Native FP32 dense centroid scoring, independent of Torch.

use super::CudaRuntime;
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, Function, Module, Stream};
use std::{ffi::c_void, sync::Arc};

const BLOCK_SIZE: u32 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseKernel {
    Tile16x32,
    Tile32x64,
}

impl DenseKernel {
    pub(super) fn function_name(self) -> &'static str {
        match self {
            Self::Tile16x32 => "xtr_dense_f32_16x32",
            Self::Tile32x64 => "xtr_dense_f32_32x64",
        }
    }

    pub(crate) fn grid(self, m: u32, n: u32, limits: (u32, u32, u32)) -> Result<(u32, u32, u32)> {
        let (tile_m, tile_n) = match self {
            Self::Tile16x32 => (16, 32),
            Self::Tile32x64 => (32, 64),
        };
        let grid = (n.div_ceil(tile_n), m.div_ceil(tile_m), 1);
        ensure!(
            m > 0 && n > 0 && grid.0 <= limits.0 && grid.1 <= limits.1,
            "Dense score matrix exceeds CUDA launch limits"
        );
        Ok(grid)
    }
}

pub(super) struct DenseKernels {
    small: Function,
    large: Function,
}

impl DenseKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            small: module.load_function(DenseKernel::Tile16x32.function_name())?,
            large: module.load_function(DenseKernel::Tile32x64.function_name())?,
        })
    }

    pub(super) fn get(&self, variant: DenseKernel) -> &Function {
        match variant {
            DenseKernel::Tile16x32 => &self.small,
            DenseKernel::Tile32x64 => &self.large,
        }
    }
}

/// The centroids remain row-major in GPU memory across score requests.
pub struct CudaCentroidIndex {
    centroids: DeviceBuffer<f32>,
    dim: usize,
    count: usize,
}

pub struct DenseScores {
    pub scores: Vec<f32>,
    /// Mean CUDA event time per launch, excluding transfers and allocations.
    pub kernel_ms: f32,
}

/// # Safety
/// The pointers address row-major FP32 buffers on `stream`'s context, of
/// sizes m*dim, n*dim, and m*n. The output must be disjoint from the inputs.
/// The buffers and the executable must stay
/// alive until the launch completes, and grid must match the chosen kernel.
pub(super) unsafe fn launch_dense(
    function: &Function,
    stream: &Stream,
    grid: (u32, u32, u32),
    mut queries: u64,
    mut centroids: u64,
    mut output: u64,
    mut m: u32,
    mut n: u32,
    mut dim: u32,
) -> Result<()> {
    let mut args = [
        std::ptr::from_mut(&mut queries).cast::<c_void>(),
        std::ptr::from_mut(&mut centroids).cast(),
        std::ptr::from_mut(&mut output).cast(),
        std::ptr::from_mut(&mut m).cast(),
        std::ptr::from_mut(&mut n).cast(),
        std::ptr::from_mut(&mut dim).cast(),
    ];
    unsafe { launch_kernel_on_stream(function, grid, (BLOCK_SIZE, 1, 1), 0, stream, &mut args) }
        .context("Launching native FP32 centroid dots")
}

impl CudaRuntime {
    pub fn upload_centroids(&mut self, values: &[f32], dim: usize) -> Result<CudaCentroidIndex> {
        ensure!(
            dim > 0 && values.len() % dim == 0,
            "Invalid centroid row layout"
        );
        u32::try_from(dim).context("Embedding dimension exceeds dense kernel ABI")?;
        let count = values.len() / dim;
        u32::try_from(count).context("Centroid count exceeds dense kernel ABI")?;
        let centroids = DeviceBuffer::from_host(&self.compute_stream, values)?;
        Ok(CudaCentroidIndex {
            centroids,
            dim,
            count,
        })
    }

    pub fn score_centroids(
        &mut self,
        index: &CudaCentroidIndex,
        queries: &[f32],
        variant: DenseKernel,
        repeats: u32,
    ) -> Result<DenseScores> {
        ensure!(
            index.centroids.storage().context().as_ref() == self.context.as_ref(),
            "Centroid index belongs to a different CUDA context"
        );
        ensure!(queries.len() % index.dim == 0, "Invalid query row layout");
        ensure!(repeats > 0, "Dense score repeat count must be positive");
        let rows = queries.len() / index.dim;
        if rows == 0 || index.count == 0 {
            return Ok(DenseScores {
                scores: Vec::new(),
                kernel_ms: 0.0,
            });
        }
        let m = u32::try_from(rows).context("Query row count exceeds dense kernel ABI")?;
        let n = u32::try_from(index.count)?;
        let dim = u32::try_from(index.dim)?;
        let grid = variant.grid(m, n, self.context.launch_limits()?.max_grid_dim())?;
        let output_len = rows
            .checked_mul(index.count)
            .context("Dense score size overflow")?;
        let queries = DeviceBuffer::from_host(&self.compute_stream, queries)?;
        let output = DeviceBuffer::<f32>::zeroed(&self.compute_stream, output_len)?;
        let function = self.dense.get(variant);
        let result = (|| -> Result<DenseScores> {
            let start = self.context.new_event()?;
            let end = self.context.new_event()?;
            start.record(&self.compute_stream)?;
            // SAFETY: validated shapes and device allocations satisfy the
            // selected grid, and the same private buffers are reused in stream order.
            for _ in 0..repeats {
                unsafe {
                    launch_dense(
                        function,
                        &self.compute_stream,
                        grid,
                        queries.cu_deviceptr(),
                        index.centroids.cu_deviceptr(),
                        output.cu_deviceptr(),
                        m,
                        n,
                        dim,
                    )?;
                }
            }
            end.record(&self.compute_stream)?;
            self.copy_stream.wait(&end)?;
            let scores = output.to_host_vec(&self.copy_stream)?;
            Ok(DenseScores {
                scores,
                kernel_ms: start.elapsed_ms(&end)? / repeats as f32,
            })
        })();
        if result.is_err() && self.compute_stream.synchronize().is_err() {
            std::mem::forget((
                index.centroids.storage().clone(),
                queries,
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

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn tiled_centroid_dots_match_scalar_with_partial_tiles() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        for (m, n, dim) in [(1, 1, 7), (17, 33, 96), (33, 65, 128), (2, 71, 13)] {
            let queries: Vec<f32> = (0..m * dim)
                .map(|i| (i as f32 * 0.23).sin() * 0.1)
                .collect();
            let centroids: Vec<f32> = (0..n * dim)
                .map(|i| (i as f32 * 0.13).cos() * 0.1)
                .collect();
            let index = runtime.upload_centroids(&centroids, dim)?;
            for variant in [DenseKernel::Tile16x32, DenseKernel::Tile32x64] {
                let result = runtime.score_centroids(&index, &queries, variant, 2)?;
                assert_eq!(result.scores.len(), m * n);
                for (row, q) in queries.chunks_exact(dim).enumerate() {
                    for (col, centroid) in centroids.chunks_exact(dim).enumerate() {
                        let expected = q
                            .iter()
                            .zip(centroid)
                            .fold(0.0f32, |acc, (&a, &b)| a.mul_add(b, acc));
                        assert!(
                            (result.scores[row * n + col] - expected).abs() <= 1e-6,
                            "{variant:?}, shape={m}x{n}x{dim}, row={row}, col={col}"
                        );
                    }
                }
                assert!(runtime
                    .score_centroids(&index, &[], variant, 1)?
                    .scores
                    .is_empty());
            }
        }
        Ok(())
    }
}
