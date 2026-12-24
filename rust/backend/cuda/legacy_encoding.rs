//! Borrow Torch's CUDA stream for native residual encoding.

use super::{
    encoding::{function_name, EncodeLaunch},
    legacy::borrow_current_stream,
    legacy_runtime::NativeDeviceRuntime,
};
use crate::backend::cpu::encoding::packed_width;
use anyhow::{ensure, Context, Result};
use cuda_core::{completion::retain_until_complete, CudaContext, Function};
use std::sync::Arc;
use tch::{Device, Kind, Tensor};

pub(crate) struct NativeCudaResidualEncoder {
    context: Arc<CudaContext>,
    function: Function,
    centroids: Tensor,
    cutoffs: Tensor,
    dim: u32,
    packed_dim: i64,
    centroid_count: u32,
    max_grid: u32,
}

impl NativeCudaResidualEncoder {
    pub(crate) fn new(
        ordinal: usize,
        nbits: u8,
        centroids: &Tensor,
        cutoffs: &Tensor,
    ) -> Result<Self> {
        let device = Device::Cuda(ordinal);
        let dims = centroids.size();
        ensure!(
            dims.len() == 2
                && dims[0] > 0
                && centroids.device() == device
                && cutoffs.device() == device
                && matches!(nbits, 2 | 4)
                && cutoffs.size() == [(1 << nbits) - 1],
            "Invalid CUDA encoder codebook"
        );
        let packed_dim = i64::try_from(packed_width(usize::try_from(dims[1])?, nbits)?)?;
        let runtime = NativeDeviceRuntime::new(ordinal)?;
        Ok(Self {
            context: runtime.context.clone(),
            function: runtime.function(function_name(nbits)?)?,
            centroids: centroids.to_kind(Kind::Half).contiguous(),
            cutoffs: cutoffs.to_kind(Kind::Float).contiguous(),
            dim: u32::try_from(dims[1])?,
            packed_dim,
            centroid_count: u32::try_from(dims[0])?,
            max_grid: runtime.max_grid.0,
        })
    }

    pub(crate) fn encode(
        &self,
        embeddings: &Tensor,
        assignments: &Tensor,
        collect_norms: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let device = Device::Cuda(self.context.ordinal());
        let rows = i64::try_from(assignments.numel())?;
        ensure!(
            embeddings.device() == device
                && assignments.device() == device
                && embeddings.kind() == Kind::Half
                && assignments.kind() == Kind::Int64
                && embeddings.size() == [rows, i64::from(self.dim)]
                && assignments.size() == [rows],
            "Invalid CUDA encoder input layout"
        );
        let packed = Tensor::empty([rows, self.packed_dim], (Kind::Uint8, device));
        let norms = collect_norms.then(|| Tensor::empty([rows], (Kind::Float, device)));
        if rows == 0 {
            return Ok((packed, norms));
        }

        let embeddings = embeddings.contiguous();
        let assignments = assignments.contiguous();
        let launch = EncodeLaunch {
            embeddings: embeddings.data_ptr() as usize as u64,
            centroids: self.centroids.data_ptr() as usize as u64,
            assignments: assignments.data_ptr() as usize as u64,
            cutoffs: self.cutoffs.data_ptr() as usize as u64,
            packed: packed.data_ptr() as usize as u64,
            norms: norms
                .as_ref()
                .map_or(0, |tensor| tensor.data_ptr() as usize as u64),
            rows: u32::try_from(rows)?,
            dim: self.dim,
            centroid_count: self.centroid_count,
        };
        let stream = borrow_current_stream(&self.context)?;
        // SAFETY: this stream belongs to the tensor's primary context. Tensor
        // layouts cover the kernel's input and output spans, and the kernel
        // bounds-checks the centroid index before reading centroid coordinates.
        let launched = unsafe { launch.run(&self.function, &stream, self.max_grid) };
        let retained = retain_until_complete(
            (
                embeddings,
                assignments,
                self.centroids.shallow_clone(),
                self.cutoffs.shallow_clone(),
                packed.shallow_clone(),
                norms.as_ref().map(Tensor::shallow_clone),
                self.function.clone(),
            ),
            &stream,
        );
        launched?;
        retained.context("Retaining native CUDA encoder buffers")?;
        Ok((packed, norms))
    }
}
