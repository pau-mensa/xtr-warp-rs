//! Tensor Core distance tiles for Lloyd centroid training.

use super::{
    assignment::{AssignmentBuffers, AssignmentKernels, AssignmentLayout, DEFAULT_SCRATCH_BYTES},
    runtime::load_packed_module,
};
use anyhow::Result;
use cuda_core::{CudaStream, DeviceBuffer};
use half::{f16, slice::HalfFloatSliceExt};
use std::sync::Arc;

pub(crate) struct CudaLloyd {
    compute: Arc<CudaStream>,
    copy: Arc<CudaStream>,
    kernels: AssignmentKernels,
    limits: (u32, u32, u32),
}

impl CudaLloyd {
    pub(crate) fn new(ordinal: usize) -> Result<Self> {
        let (context, module) = load_packed_module(ordinal)?;
        Ok(Self {
            compute: context.new_stream()?,
            copy: context.new_stream()?,
            kernels: AssignmentKernels::load(&module)?,
            limits: context.launch_limits()?.max_grid_dim(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assign(
        &mut self,
        data: &[f32],
        norms: &[f32],
        centroids: &[f32],
        dim: usize,
        data_tile: usize,
        centroid_tile: usize,
        best: &mut [f32],
        ids: &mut [usize],
    ) -> Result<()> {
        let cols = centroid_tile.min(centroids.len() / dim);
        for (tile, centers) in centroids.chunks(cols * dim).enumerate() {
            let layout = AssignmentLayout::new(
                dim,
                centers.len() / dim,
                self.limits,
                DEFAULT_SCRATCH_BYTES,
            )?;
            let half: Vec<f16> = centers.iter().copied().map(f16::from_f32).collect();
            let center_norms: Vec<_> = half
                .chunks_exact(dim)
                .map(|row| {
                    let sum: f32 = row
                        .iter()
                        .map(|value| {
                            let value = value.to_f32();
                            f16::from_f32(value * value).to_f32()
                        })
                        .sum();
                    f16::from_f32(sum)
                })
                .collect();
            let centers = Arc::new(DeviceBuffer::<u16>::from_host(
                &self.compute,
                half.reinterpret_cast(),
            )?);
            let center_norms = Arc::new(DeviceBuffer::<u16>::from_host(
                &self.compute,
                center_norms.reinterpret_cast(),
            )?);
            for start in (0..norms.len()).step_by(data_tile) {
                let end = start.saturating_add(data_tile).min(norms.len());
                let (local_ids, scores) = self.score(
                    &layout,
                    &data[start * dim..end * dim],
                    &norms[start..end],
                    &centers,
                    &center_norms,
                )?;
                for (offset, (id, score)) in local_ids.into_iter().zip(scores).enumerate() {
                    let row = start + offset;
                    let distance = -score;
                    if distance < best[row] {
                        best[row] = distance;
                        ids[row] = tile * cols + usize::try_from(id)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn score(
        &mut self,
        layout: &AssignmentLayout,
        data: &[f32],
        norms: &[f32],
        centers: &Arc<DeviceBuffer<u16>>,
        center_norms: &Arc<DeviceBuffer<u16>>,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let rows = norms.len();
        let data: Vec<_> = data.iter().copied().map(f16::from_f32).collect();
        let norms: Vec<_> = norms.iter().copied().map(f16::from_f32).collect();
        let data = DeviceBuffer::<u16>::from_host(&self.compute, data.reinterpret_cast())?;
        let norms = DeviceBuffer::<u16>::from_host(&self.compute, norms.reinterpret_cast())?;
        let scratch = DeviceBuffer::<u64>::zeroed(&self.compute, layout.scratch_entries(rows))?;
        let ids = DeviceBuffer::<i64>::zeroed(&self.compute, rows)?;
        let scores = DeviceBuffer::<f32>::zeroed(&self.compute, rows)?;
        let buffers = AssignmentBuffers {
            embeddings: data.cu_deviceptr(),
            centroids: centers.cu_deviceptr(),
            candidates: scratch.cu_deviceptr(),
            output: ids.cu_deviceptr(),
            row_norms: norms.cu_deviceptr(),
            center_norms: center_norms.cu_deviceptr(),
            scores: scores.cu_deviceptr(),
        };
        let result = (|| -> Result<(Vec<i64>, Vec<f32>)> {
            // SAFETY: row and center spans match the codebook and the norm
            // vectors. Both outputs are owned for the duration of the launch.
            unsafe { layout.run(&self.kernels, &self.compute, buffers, rows) }?;
            self.copy.wait(&self.compute.record_event(None)?)?;
            Ok((
                ids.to_host_vec(&self.copy)?,
                scores.to_host_vec(&self.copy)?,
            ))
        })();
        if result.is_err()
            && self
                .compute
                .synchronize()
                .and_then(|_| self.copy.synchronize())
                .is_err()
        {
            std::mem::forget((
                data,
                norms,
                scratch,
                ids,
                scores,
                centers.clone(),
                center_norms.clone(),
                self.kernels.clone(),
                self.compute.clone(),
                self.copy.clone(),
            ));
        }
        result
    }
}
