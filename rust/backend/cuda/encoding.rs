//! Runtime for the CUDA post-assignment residual encoder.

use super::{
    assignment::{AssignmentBuffers, AssignmentKernels, AssignmentLayout, DEFAULT_SCRATCH_BYTES},
    runtime::load_packed_module,
};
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
        1 => Ok("xtr_encode_assigned_1bit"),
        2 => Ok("xtr_encode_assigned_2bit"),
        4 => Ok("xtr_encode_assigned_4bit"),
        _ => anyhow::bail!("nbits must be 1, 2, or 4"),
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
    assignment: AssignmentKernels,
    layout: AssignmentLayout,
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
        let limits = context.launch_limits()?.max_grid_dim();
        let assignment = AssignmentKernels::load(&module)?;
        let layout = AssignmentLayout::new(
            dim as usize,
            centroid_count as usize,
            limits,
            DEFAULT_SCRATCH_BYTES,
        )?;
        let max_grid = limits.0;
        let centroids = Arc::new(DeviceBuffer::from_host(
            &compute,
            centroids.reinterpret_cast(),
        )?);
        let cutoffs = Arc::new(DeviceBuffer::from_host(&compute, cutoffs)?);
        Ok(Self {
            compute,
            assignment,
            layout,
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
        let input = DeviceBuffer::<u16>::from_host(&self.compute, embeddings.reinterpret_cast())?;
        let assignments = DeviceBuffer::<i64>::from_host(&self.compute, codes)?;
        Ok(self
            .encode_assigned(&input, &assignments, collect_norms, false)?
            .1)
    }

    /// Keep the embeddings and their assignments on the encoding device
    /// through quantization. Return only the arrays written by the index builder.
    pub(crate) fn assign_and_encode(
        &self,
        embeddings: &[f16],
        collect_norms: bool,
    ) -> Result<(Vec<i64>, EncodedResiduals)> {
        let dim = self.dim as usize;
        ensure!(
            embeddings.len() % dim == 0,
            "Invalid CUDA assignment embedding layout"
        );
        let rows = embeddings.len() / dim;
        let input = DeviceBuffer::<u16>::from_host(&self.compute, embeddings.reinterpret_cast())?;
        // SAFETY: assignment completes the codes and scratch on the
        // allocation stream before the residual encoder consumes them.
        let assignments = unsafe { DeviceBuffer::<i64>::uninitialized_async(&self.compute, rows)? };
        let scratch = unsafe {
            DeviceBuffer::<u64>::uninitialized_async(
                &self.compute,
                self.layout.scratch_entries(rows),
            )?
        };
        let buffers = AssignmentBuffers {
            embeddings: input.cu_deviceptr(),
            centroids: self.centroids.cu_deviceptr(),
            candidates: scratch.cu_deviceptr(),
            output: assignments.cu_deviceptr(),
            ..Default::default()
        };
        unsafe {
            self.layout
                .run(&self.assignment, &self.compute, buffers, rows)?
        };
        self.encode_assigned(&input, &assignments, collect_norms, true)
    }

    fn encode_assigned(
        &self,
        input: &DeviceBuffer<u16>,
        codes: &DeviceBuffer<i64>,
        collect_norms: bool,
        read_codes: bool,
    ) -> Result<(Vec<i64>, EncodedResiduals)> {
        if codes.is_empty() {
            return Ok((
                Vec::new(),
                EncodedResiduals {
                    packed: Vec::new(),
                    norms: collect_norms.then(Vec::new),
                    cap_scales: None,
                },
            ));
        }
        let rows = u32::try_from(codes.len())?;
        let packed_len = codes
            .len()
            .checked_mul(self.packed_dim)
            .context("Packed row count overflow")?;
        // SAFETY: the encoder writes each row and optional norm before readback.
        let output = unsafe { DeviceBuffer::<u8>::uninitialized_async(&self.compute, packed_len)? };
        let norms = collect_norms
            .then(|| unsafe {
                DeviceBuffer::<f32>::uninitialized_async(&self.compute, codes.len())
            })
            .transpose()?;
        let launch = EncodeLaunch {
            embeddings: input.cu_deviceptr(),
            centroids: self.centroids.cu_deviceptr(),
            assignments: codes.cu_deviceptr(),
            cutoffs: self.cutoffs.cu_deviceptr(),
            packed: output.cu_deviceptr(),
            norms: norms.as_ref().map_or(0, DeviceBuffer::cu_deviceptr),
            rows,
            dim: self.dim,
            centroid_count: self.centroid_count,
        };
        let result = (|| {
            // SAFETY: both entry points validate row spans and produce
            // in-range assignments for this codebook.
            unsafe { launch.run(&self.function, &self.compute, self.max_grid) }?;
            let packed = output.to_host_vec(&self.compute)?;
            let norms = norms
                .as_ref()
                .map(|norms| norms.to_host_vec(&self.compute))
                .transpose()?;
            let assignments = if read_codes {
                codes.to_host_vec(&self.compute)?
            } else {
                Vec::new()
            };
            Ok((
                assignments,
                EncodedResiduals {
                    packed,
                    norms,
                    cap_scales: None,
                },
            ))
        })();
        if result.is_err() && self.compute.synchronize().is_err() {
            std::mem::forget((
                input.storage().clone(),
                codes.storage().clone(),
                output,
                norms,
                self.centroids.clone(),
                self.cutoffs.clone(),
                self.function.clone(),
                self.compute.clone(),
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
            for nbits in [1, 2, 4] {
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
                let expected_ids = super::super::CudaCentroidAssigner::new(0, dim, &centroids)?
                    .assign(&embeddings)?;
                let expected_encoded = cuda.encode(&embeddings, &expected_ids, true)?;
                let (assigned, encoded) = cuda.assign_and_encode(&embeddings, true)?;
                assert_eq!(assigned, expected_ids);
                assert_eq!(encoded.packed, expected_encoded.packed);
                assert_eq!(encoded.norms, expected_encoded.norms);
                assert!(cuda.encode(&[], &[], false)?.packed.is_empty());
                assert!(cuda.encode(&embeddings[..dim], &[3], false).is_err());
            }
        }
        let packed: Vec<u8> = (0..=255).collect();
        for nbits in [1, 2, 4] {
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
