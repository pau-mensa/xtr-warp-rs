//! Torch stream and tensor adapter for bounded native centroid assignment.

use super::{
    assignment::{AssignmentBuffers, AssignmentKernels, AssignmentLayout, DEFAULT_SCRATCH_BYTES},
    legacy::borrow_current_stream,
    legacy_runtime::NativeDeviceRuntime,
};
use anyhow::{ensure, Context, Result};
use cuda_core::completion::retain_until_complete;
use tch::{Device, Kind, Tensor};

pub(crate) struct NativeCudaCentroidAssigner {
    runtime: NativeDeviceRuntime,
    centroids: Tensor,
    kernels: AssignmentKernels,
    layout: AssignmentLayout,
}

impl NativeCudaCentroidAssigner {
    pub(crate) fn new(ordinal: usize, centroids: &Tensor) -> Result<Self> {
        let shape = centroids.size();
        ensure!(
            shape.len() == 2 && centroids.device() == Device::Cuda(ordinal),
            "Invalid CUDA assignment codebook"
        );
        let runtime = NativeDeviceRuntime::new(ordinal)?;
        let layout = AssignmentLayout::new(
            usize::try_from(shape[1])?,
            usize::try_from(shape[0])?,
            runtime.max_grid,
            DEFAULT_SCRATCH_BYTES,
        )?;
        let kernels = AssignmentKernels {
            tiles: runtime.function("xtr_assign_centroid_tiles")?,
            reduce: runtime.function("xtr_assign_centroid_finish")?,
        };
        Ok(Self {
            runtime,
            centroids: centroids.to_kind(Kind::Half).contiguous(),
            kernels,
            layout,
        })
    }

    pub(crate) fn runtime(&self) -> &NativeDeviceRuntime {
        &self.runtime
    }

    pub(crate) fn assign(&self, embeddings: &Tensor) -> Result<Tensor> {
        let device = Device::Cuda(self.runtime.context.ordinal());
        let shape = embeddings.size();
        ensure!(
            shape.len() == 2
                && shape[1] == i64::from(self.layout.dim)
                && embeddings.device() == device
                && embeddings.kind() == Kind::Half,
            "Invalid CUDA assignment embedding layout"
        );
        let rows = usize::try_from(shape[0])?;
        let output = Tensor::empty([shape[0]], (Kind::Int64, device));
        if rows == 0 {
            return Ok(output);
        }

        let embeddings = embeddings.contiguous();
        let scratch = Tensor::empty(
            [i64::try_from(self.layout.scratch_entries(rows))?],
            (Kind::Int64, device),
        );
        let buffers = AssignmentBuffers {
            embeddings: embeddings.data_ptr() as usize as u64,
            centroids: self.centroids.data_ptr() as usize as u64,
            candidates: scratch.data_ptr() as usize as u64,
            output: output.data_ptr() as usize as u64,
            ..AssignmentBuffers::default()
        };
        let stream = borrow_current_stream(&self.runtime.context)?;
        // SAFETY: all tensors cover the validated row spans on the primary
        // context. Windows reuse scratch in order on the producing stream.
        let launched = unsafe { self.layout.run(&self.kernels, &stream, buffers, rows) };
        let retained = retain_until_complete(
            (
                embeddings,
                self.centroids.shallow_clone(),
                scratch,
                output.shallow_clone(),
                self.kernels.clone(),
            ),
            &stream,
        );
        launched?;
        retained.context("Retaining native CUDA assignment buffers")?;
        Ok(output)
    }
}
