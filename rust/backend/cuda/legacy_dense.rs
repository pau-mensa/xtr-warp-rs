//! Torch tensor adapter for the portable native FP32 centroid GEMM.

use super::{
    dense::launch_dense, legacy::borrow_current_stream, legacy_runtime::NativeDeviceRuntime,
    DenseKernel,
};
use anyhow::{ensure, Context, Result};
use cuda_core::{completion::retain_until_complete, CudaContext, Function};
use std::sync::Arc;
use tch::{Device, Kind, Tensor};

pub(crate) struct NativeDenseGemm {
    context: Arc<CudaContext>,
    function: Function,
    variant: DenseKernel,
    max_grid: (u32, u32, u32),
}

impl NativeDenseGemm {
    pub(crate) fn new(runtime: &NativeDeviceRuntime, mode: &str) -> Result<Self> {
        let variant = match mode {
            "16x32" => DenseKernel::Tile16x32,
            "1" | "32x64" => DenseKernel::Tile32x64,
            _ => anyhow::bail!("Unknown native GEMM tile {mode}"),
        };
        let function = runtime.function(variant.function_name())?;
        Ok(Self {
            context: runtime.context.clone(),
            function,
            variant,
            max_grid: runtime.max_grid,
        })
    }

    pub(crate) fn score(&self, queries: &Tensor, centroids: &Tensor) -> Result<Tensor> {
        let device = Device::Cuda(self.context.ordinal());
        ensure!(
            matches!(queries.dim(), 2 | 3)
                && centroids.dim() == 2
                && queries.device() == device
                && centroids.device() == device,
            "Invalid CUDA centroid GEMM tensor layout"
        );
        let mut shape = queries.size();
        let last = shape.len() - 1;
        let dim = shape[last];
        ensure!(
            dim > 0 && centroids.size()[1] == dim,
            "Centroid GEMM dimension mismatch"
        );
        let rows = queries.numel() / usize::try_from(dim)?;
        let count = centroids.size()[0];
        shape[last] = count;
        if rows == 0 || count == 0 {
            return Ok(Tensor::empty(&shape, (Kind::Float, device)));
        }
        let m = u32::try_from(rows).context("Query rows exceed dense kernel ABI")?;
        let n = u32::try_from(count)?;
        let dim = u32::try_from(dim)?;
        let grid = self.variant.grid(m, n, self.max_grid)?;
        let queries = queries.to_kind(Kind::Float).contiguous();
        let centroids = centroids.to_kind(Kind::Float).contiguous();
        let output = Tensor::empty(&shape, (Kind::Float, device));
        let stream = borrow_current_stream(&self.context)?;
        // SAFETY: row-major typed tensors have the required dimensions and
        // share the primary context. The kernel masks both output edges.
        let launched = unsafe {
            launch_dense(
                &self.function,
                &stream,
                grid,
                queries.data_ptr() as usize as u64,
                centroids.data_ptr() as usize as u64,
                output.data_ptr() as usize as u64,
                m,
                n,
                dim,
            )
        };
        let retained = retain_until_complete(
            (
                queries,
                centroids,
                output.shallow_clone(),
                self.function.clone(),
            ),
            &stream,
        );
        launched?;
        retained.context("Retaining native centroid GEMM allocations")?;
        Ok(output)
    }
}
