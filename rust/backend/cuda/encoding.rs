//! Runtime for the CUDA post-assignment residual encoder.

use super::runtime::load_packed_module;
use crate::backend::cpu::encoding::{packed_width, validate_cutoffs, EncodedResiduals};
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, CudaStream, DeviceBuffer, Function};
use half::{f16, slice::HalfFloatSliceExt};
use std::ffi::c_void;
use std::sync::Arc;

const BLOCK_THREADS: u32 = 128;
const ROWS_PER_BLOCK: u32 = BLOCK_THREADS / 32;

pub(super) fn function_name(nbits: u8) -> Result<&'static str> {
    match nbits {
        2 => Ok("xtr_encode_assigned_2bit"),
        4 => Ok("xtr_encode_assigned_4bit"),
        _ => anyhow::bail!("nbits must be 2 or 4"),
    }
}

pub(super) struct EncodeLaunch {
    pub embeddings: u64,
    pub centroids: u64,
    pub assignments: u64,
    pub cutoffs: u64,
    pub packed: u64,
    pub norms: u64,
    pub rows: u32,
    pub dim: u32,
    pub centroid_count: u32,
}

impl EncodeLaunch {
    /// The caller provides disjoint output allocations, validated input row
    /// spans, and an initialized codebook on the supplied stream's context.
    pub unsafe fn run(
        mut self,
        function: &Function,
        stream: &CudaStream,
        max_grid: u32,
    ) -> Result<()> {
        let grid = self.rows.div_ceil(ROWS_PER_BLOCK);
        ensure!(
            grid > 0 && grid <= max_grid,
            "Encoder row count exceeds CUDA grid capacity"
        );
        let mut args = [
            std::ptr::from_mut(&mut self.embeddings).cast::<c_void>(),
            std::ptr::from_mut(&mut self.centroids).cast(),
            std::ptr::from_mut(&mut self.assignments).cast(),
            std::ptr::from_mut(&mut self.cutoffs).cast(),
            std::ptr::from_mut(&mut self.packed).cast(),
            std::ptr::from_mut(&mut self.norms).cast(),
            std::ptr::from_mut(&mut self.rows).cast(),
            std::ptr::from_mut(&mut self.dim).cast(),
            std::ptr::from_mut(&mut self.centroid_count).cast(),
        ];
        unsafe {
            launch_kernel_on_stream(
                function,
                (grid, 1, 1),
                (BLOCK_THREADS, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Launching native CUDA residual encoder")
    }
}

/// A resident FP16 codebook for encoding successive assigned batches.
pub struct CudaResidualEncoder {
    compute: Arc<CudaStream>,
    copy: Arc<CudaStream>,
    function: Function,
    centroids: Arc<DeviceBuffer<u16>>,
    cutoffs: Arc<DeviceBuffer<f32>>,
    dim: u32,
    packed_dim: usize,
    centroid_count: u32,
    max_grid: u32,
}

impl CudaResidualEncoder {
    pub fn new(
        ordinal: usize,
        dim: usize,
        nbits: u8,
        centroids: &[f16],
        cutoffs: &[f32],
    ) -> Result<Self> {
        let packed_dim = packed_width(dim, nbits)?;
        validate_cutoffs(cutoffs, nbits)?;
        ensure!(
            !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid encoder centroid layout"
        );
        let centroid_count = u32::try_from(centroids.len() / dim)?;
        let dim = u32::try_from(dim)?;
        let (context, module) = load_packed_module(ordinal)?;
        let function = module.load_function(function_name(nbits)?)?;
        let compute = context.new_stream()?;
        let copy = context.new_stream()?;
        let max_grid = context.launch_limits()?.max_grid_dim().0;
        let centroids = Arc::new(DeviceBuffer::from_host(
            &compute,
            centroids.reinterpret_cast(),
        )?);
        let cutoffs = Arc::new(DeviceBuffer::from_host(&compute, cutoffs)?);
        Ok(Self {
            compute,
            copy,
            function,
            centroids,
            cutoffs,
            dim,
            packed_dim,
            centroid_count,
            max_grid,
        })
    }

    pub fn encode(
        &mut self,
        embeddings: &[f16],
        codes: &[i64],
        collect_norms: bool,
    ) -> Result<EncodedResiduals> {
        ensure!(
            codes.len().checked_mul(self.dim as usize) == Some(embeddings.len()),
            "Embeddings and assignments do not match encoder dimension"
        );
        ensure!(
            codes
                .iter()
                .all(|&code| (0..i64::from(self.centroid_count)).contains(&code)),
            "Centroid assignment out of range"
        );
        if codes.is_empty() {
            return Ok(EncodedResiduals {
                packed: Vec::new(),
                norms: collect_norms.then(Vec::new),
            });
        }
        let rows = u32::try_from(codes.len())?;
        let packed_len = codes
            .len()
            .checked_mul(self.packed_dim)
            .context("Packed row count overflow")?;
        let input = DeviceBuffer::<u16>::from_host(&self.compute, embeddings.reinterpret_cast())?;
        let assignments = DeviceBuffer::<i64>::from_host(&self.compute, codes)?;
        let output = DeviceBuffer::<u8>::zeroed(&self.compute, packed_len)?;
        let norms = collect_norms
            .then(|| DeviceBuffer::<f32>::zeroed(&self.compute, codes.len()))
            .transpose()?;
        let launch = EncodeLaunch {
            embeddings: input.cu_deviceptr(),
            centroids: self.centroids.cu_deviceptr(),
            assignments: assignments.cu_deviceptr(),
            cutoffs: self.cutoffs.cu_deviceptr(),
            packed: output.cu_deviceptr(),
            norms: norms.as_ref().map_or(0, DeviceBuffer::cu_deviceptr),
            rows,
            dim: self.dim,
            centroid_count: self.centroid_count,
        };
        let result = (|| -> Result<EncodedResiduals> {
            // SAFETY: checked row shapes, assignments, and cutoff dimensions
            // match the private buffers. A warp writes just its assigned row.
            unsafe { launch.run(&self.function, &self.compute, self.max_grid) }?;
            self.copy.wait(&self.compute.record_event(None)?)?;
            let packed = output.to_host_vec(&self.copy)?;
            let norms = norms
                .as_ref()
                .map(|norms| norms.to_host_vec(&self.copy))
                .transpose()?;
            Ok(EncodedResiduals { packed, norms })
        })();
        if result.is_err()
            && self
                .compute
                .synchronize()
                .and_then(|_| self.copy.synchronize())
                .is_err()
        {
            // Keep resources alive if stream failure prevents establishing completion.
            std::mem::forget((
                input,
                assignments,
                output,
                norms,
                self.centroids.clone(),
                self.cutoffs.clone(),
                self.function.clone(),
                self.compute.clone(),
                self.copy.clone(),
            ));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::encoding::ResidualEncoder;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn native_encoder_matches_cpu_bytes_with_warp_and_row_tails() -> Result<()> {
        for dim in [8, 128, 136] {
            for nbits in [2, 4] {
                let centroids: Vec<_> = (0..3 * dim)
                    .map(|i| f16::from_f32((i % 19) as f32 * 0.0004))
                    .collect();
                let embeddings: Vec<_> = (0..17 * dim)
                    .map(|i| f16::from_f32((i % 29) as f32 * 0.125 - 2.0))
                    .collect();
                let codes: Vec<_> = (0..17).map(|i| i % 3).collect();
                let cutoffs: Vec<_> = (0..((1 << nbits) - 1))
                    .map(|i| (i / 2) as f32 * 0.25 - 0.5)
                    .collect();
                let cpu = ResidualEncoder::new(dim, nbits, centroids.clone(), cutoffs.clone())?;
                let mut cuda = CudaResidualEncoder::new(0, dim, nbits, &centroids, &cutoffs)?;
                let expected = cpu.encode(&embeddings, &codes, true)?;
                let actual = cuda.encode(&embeddings, &codes, true)?;
                assert_eq!(actual.packed, expected.packed);
                for (value, expected) in actual.norms.unwrap().iter().zip(expected.norms.unwrap()) {
                    assert!((value - expected).abs() <= 2e-6 * expected);
                }
                let actual = cuda.encode(&embeddings, &codes, false)?;
                assert_eq!(actual.packed, expected.packed);
                assert!(actual.norms.is_none());
                assert!(cuda.encode(&[], &[], false)?.packed.is_empty());
                assert!(cuda.encode(&embeddings[..dim], &[3], false).is_err());
            }
        }
        let packed: Vec<u8> = (0..=255).collect();
        for nbits in [2, 4] {
            let buckets = crate::backend::cpu::residual::decode_packed_bytes(&packed, nbits)?;
            let embeddings: Vec<_> = buckets
                .into_iter()
                .map(|value| f16::from_f32(f32::from(value)))
                .collect();
            let cutoffs: Vec<_> = (1..1 << nbits).map(|value| value as f32 - 0.5).collect();
            let mut cuda = CudaResidualEncoder::new(0, 8, nbits, &[f16::ZERO; 8], &cutoffs)?;
            assert_eq!(
                cuda.encode(&embeddings, &vec![0; embeddings.len() / 8], false)?
                    .packed,
                packed
            );
        }
        Ok(())
    }
}
