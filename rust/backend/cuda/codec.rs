//! Device codec statistics from held-out embeddings and streamed norms.

use super::{
    assignment::{AssignmentBuffers, AssignmentKernels, AssignmentLayout, DEFAULT_SCRATCH_BYTES},
    runtime::load_packed_module,
};
use crate::backend::cpu::codec_stats::BucketParameters;
use anyhow::{ensure, Context, Result};
use cuda_core::{
    launch_kernel_on_stream, memory::memset_d8_async, CudaStream, DeviceBuffer, Function, Module,
};
use half::{f16, slice::HalfFloatSliceExt};
use std::ffi::c_void;
use std::io::{Read, Seek};
use std::sync::Arc;

const LANES: u32 = 128;
const HISTOGRAM: usize = 1 << 16;

pub(crate) fn fit(
    ordinal: usize,
    dim: usize,
    centroids: &[f16],
    samples: &[f16],
    nbits: u8,
) -> Result<(BucketParameters, Vec<f32>, f32)> {
    ensure!(
        dim > 0
            && !samples.is_empty()
            && samples.len() % dim == 0
            && !centroids.is_empty()
            && centroids.len() % dim == 0,
        "Invalid CUDA codec sample layout"
    );
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
    let rows = samples.len() / dim;
    let elements =
        u32::try_from(samples.len()).context("CUDA codec sample exceeds the element limit")?;
    let (context, module) = load_packed_module(ordinal)?;
    let limits = context.launch_limits()?.max_grid_dim();
    ensure!(
        rows <= limits.0 as usize,
        "CUDA codec sample exceeds grid limits"
    );
    let layout = AssignmentLayout::new(dim, centroids.len() / dim, limits, DEFAULT_SCRATCH_BYTES)?;
    let assignment = AssignmentKernels::load(&module)?;
    let stream = context.new_stream()?;
    let data = DeviceBuffer::<u16>::from_host(&stream, samples.reinterpret_cast())?;
    let centers = DeviceBuffer::<u16>::from_host(&stream, centroids.reinterpret_cast())?;
    let hist = DeviceBuffer::<u32>::zeroed(&stream, HISTOGRAM)?;
    let absolute_sums = DeviceBuffer::<f64>::zeroed(&stream, dim)?;
    let invalid = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
    let buckets = 1u32 << nbits;
    // SAFETY: assignment, observation and statistic kernels initialize
    // their allocations before the same-stream consumers.
    unsafe {
        let codes = DeviceBuffer::<i64>::uninitialized_async(&stream, rows)?;
        let scratch =
            DeviceBuffer::<u64>::uninitialized_async(&stream, layout.scratch_entries(rows))?;
        layout.run(
            &assignment,
            &stream,
            AssignmentBuffers {
                embeddings: data.cu_deviceptr(),
                centroids: centers.cu_deviceptr(),
                candidates: scratch.cu_deviceptr(),
                output: codes.cu_deviceptr(),
                ..Default::default()
            },
            rows,
        )?;
        let norms = DeviceBuffer::<f32>::uninitialized_async(&stream, rows)?;
        let mut ptrs = [
            data.cu_deviceptr(),
            centers.cu_deviceptr(),
            codes.cu_deviceptr(),
            hist.cu_deviceptr(),
            absolute_sums.cu_deviceptr(),
            norms.cu_deviceptr(),
            invalid.cu_deviceptr(),
        ];
        let mut dims = u32::try_from(dim)?;
        let mut args = ptrs.iter_mut().map(arg).collect::<Vec<_>>();
        args.push(arg(&mut dims));
        launch(
            &module.load_function("xtr_codec_observe")?,
            &stream,
            rows as u32,
            LANES,
            &mut args,
        )?;

        let quantiles =
            DeviceBuffer::<f32>::uninitialized_async(&stream, (2 * buckets - 1) as usize)?;
        let mut ptr = hist.cu_deviceptr();
        let mut quantile_ptr = quantiles.cu_deviceptr();
        let mut elements = elements;
        let mut bucket_count = buckets;
        launch(
            &module.load_function("xtr_codec_quantiles")?,
            &stream,
            1,
            32,
            &mut [
                arg(&mut ptr),
                arg(&mut quantile_ptr),
                arg(&mut elements),
                arg(&mut bucket_count),
            ],
        )?;

        let means = DeviceBuffer::<f32>::uninitialized_async(&stream, dim)?;
        let mut sums = absolute_sums.cu_deviceptr();
        let mut mean_ptr = means.cu_deviceptr();
        let mut rows_u32 = rows as u32;
        launch(
            &module.load_function("xtr_codec_means")?,
            &stream,
            dims.div_ceil(LANES),
            LANES,
            &mut [
                arg(&mut sums),
                arg(&mut mean_ptr),
                arg(&mut dims),
                arg(&mut rows_u32),
            ],
        )?;

        let rank = rows - rows / 4 - 1;
        let mut select = NormRanks::new(&stream, &module, [rank; 2])?;
        select.scan(|select, shift| select.observe(norms.cu_deviceptr(), rows, shift))?;
        let threshold = select.threshold(-1.0, 0.0, 0, rows)?;
        ensure!(
            invalid.to_host_vec(&stream)?[0] == 0,
            "Held-out residuals must be finite"
        );
        let quantiles = quantiles.to_host_vec(&stream)?;
        Ok((
            BucketParameters {
                cutoffs: quantiles.iter().copied().skip(1).step_by(2).collect(),
                weights: quantiles.into_iter().step_by(2).collect(),
            },
            means.to_host_vec(&stream)?,
            threshold,
        ))
    }
}

/// Read the on-disk stream in bounded blocks, advancing the two order
/// statistics on CUDA. The scalar result is ready for NPY publication.
pub(crate) fn streamed_threshold(
    ordinal: usize,
    file: &mut std::fs::File,
    count: usize,
    ranks: [usize; 2],
    fraction: f64,
    old: f64,
    old_count: i64,
) -> Result<f32> {
    const BLOCK_BYTES: usize = 8 * 1024 * 1024;
    let (context, module) = load_packed_module(ordinal)?;
    let stream = context.new_stream()?;
    let mut select = NormRanks::new(&stream, &module, ranks)?;
    let mut bytes = vec![0; BLOCK_BYTES];
    select.scan(|select, shift| {
        file.rewind()?;
        for start in (0..count).step_by(BLOCK_BYTES / 4) {
            let rows = (count - start).min(BLOCK_BYTES / 4);
            let block = &mut bytes[..rows * 4];
            file.read_exact(block)?;
            let device = DeviceBuffer::<u8>::from_host(&stream, block)?;
            select.observe(device.cu_deviceptr(), rows, shift)?;
            // SAFETY: the histogram launch and this deallocation share the same stream.
            unsafe { device.drop_async(&stream)? };
        }
        Ok(())
    })?;
    select.threshold(fraction, old, old_count.max(0) as u64, count)
}

struct NormRanks<'a> {
    stream: &'a Arc<CudaStream>,
    histogram: Function,
    keep: Function,
    finish: Function,
    bins: DeviceBuffer<u64>,
    prefixes: DeviceBuffer<u32>,
    ranks: DeviceBuffer<u64>,
    invalid: DeviceBuffer<u32>,
}

impl<'a> NormRanks<'a> {
    fn new(stream: &'a Arc<CudaStream>, module: &Arc<Module>, ranks: [usize; 2]) -> Result<Self> {
        Ok(Self {
            stream,
            histogram: module.load_function("xtr_norm_histogram")?,
            keep: module.load_function("xtr_norm_keep_digit")?,
            finish: module.load_function("xtr_norm_threshold")?,
            bins: DeviceBuffer::zeroed(stream, 512)?,
            prefixes: DeviceBuffer::zeroed(stream, 2)?,
            ranks: DeviceBuffer::from_host(stream, &ranks.map(|n| n as u64))?,
            invalid: DeviceBuffer::zeroed(stream, 1)?,
        })
    }

    fn scan(&mut self, mut observe: impl FnMut(&Self, u32) -> Result<()>) -> Result<()> {
        for mut shift in [24u32, 16, 8, 0] {
            self.stream.context().bind_to_thread()?;
            let mut bins = self.bins.cu_deviceptr();
            // SAFETY: reusing the histogram on its allocation stream.
            unsafe { memset_d8_async(bins, 0, self.bins.num_bytes(), self.stream.cu_stream())? };
            observe(self, shift)?;
            let mut prefixes = self.prefixes.cu_deviceptr();
            let mut ranks = self.ranks.cu_deviceptr();
            // SAFETY: the histogram covered all samples and has 256 bins for each rank.
            unsafe {
                launch(
                    &self.keep,
                    self.stream,
                    1,
                    2,
                    &mut [
                        arg(&mut bins),
                        arg(&mut prefixes),
                        arg(&mut ranks),
                        arg(&mut shift),
                    ],
                )?
            };
        }
        Ok(())
    }

    fn observe(&self, mut values: u64, count: usize, mut shift: u32) -> Result<()> {
        let mut count_arg = count as u64;
        let mut prefixes = self.prefixes.cu_deviceptr();
        let mut bins = self.bins.cu_deviceptr();
        let mut invalid = self.invalid.cu_deviceptr();
        // SAFETY: both callers pass count consecutive FP32 norms in the
        // current context, initialized before this launch on this stream.
        unsafe {
            launch(
                &self.histogram,
                self.stream,
                u32::try_from(count.div_ceil(LANES as usize))?,
                LANES,
                &mut [
                    arg(&mut values),
                    arg(&mut prefixes),
                    arg(&mut bins),
                    arg(&mut invalid),
                    arg(&mut count_arg),
                    arg(&mut shift),
                ],
            )
        }
    }

    fn threshold(
        &self,
        mut fraction: f64,
        mut old: f64,
        mut old_count: u64,
        count: usize,
    ) -> Result<f32> {
        let mut count = count as u64;
        let mut prefixes = self.prefixes.cu_deviceptr();
        let mut invalid = self.invalid.cu_deviceptr();
        // SAFETY: the result kernel writes its single output value.
        let result = unsafe { DeviceBuffer::<f32>::uninitialized_async(self.stream, 1)? };
        let mut output = result.cu_deviceptr();
        unsafe {
            launch(
                &self.finish,
                self.stream,
                1,
                1,
                &mut [
                    arg(&mut prefixes),
                    arg(&mut invalid),
                    arg(&mut output),
                    arg(&mut fraction),
                    arg(&mut old),
                    arg(&mut old_count),
                    arg(&mut count),
                ],
            )?
        };
        Ok(result.to_host_vec(self.stream)?[0])
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

unsafe fn launch(
    function: &Function,
    stream: &CudaStream,
    grid: u32,
    lanes: u32,
    args: &mut [*mut c_void],
) -> Result<()> {
    unsafe { launch_kernel_on_stream(function, (grid, 1, 1), (lanes, 1, 1), 0, stream, args) }
        .context("Launching CUDA codec statistics")
}

/// Sample recalibration across compacted posting blocks on the selected GPU.
pub(crate) struct PackedStatistics {
    module: Arc<Module>,
    stream: Arc<CudaStream>,
    observe: Function,
    weights: DeviceBuffer<f32>,
    sums: DeviceBuffer<f64>,
    norms: DeviceBuffer<f32>,
    rows: usize,
    dim: u32,
    nbits: u32,
}

impl PackedStatistics {
    pub(crate) fn new(
        ordinal: usize,
        dim: usize,
        nbits: u8,
        weights: &[f32],
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(nbits, 1 | 2 | 4) && weights.len() == 1 << nbits,
            "Invalid residual weights"
        );
        ensure!(
            dim > 0 && dim % (8 / usize::from(nbits)) == 0,
            "Invalid packed dimension"
        );
        let (context, module) = load_packed_module(ordinal)?;
        let stream = context.new_stream()?;
        let observe = module.load_function("xtr_compacted_residual_statistics")?;
        let weights = DeviceBuffer::from_host(&stream, weights)?;
        let sums = DeviceBuffer::zeroed(&stream, dim)?;
        // SAFETY: observe initializes the sample norm prefix before finish reads it.
        let norms = unsafe { DeviceBuffer::uninitialized_async(&stream, capacity)? };
        Ok(Self {
            module,
            stream,
            observe,
            weights,
            sums,
            norms,
            rows: 0,
            dim: u32::try_from(dim)?,
            nbits: u32::from(nbits),
        })
    }

    pub(crate) fn observe(&mut self, packed: &[u8]) -> Result<()> {
        let width = self.dim as usize / (8 / self.nbits as usize);
        ensure!(packed.len() % width == 0, "Invalid packed sample layout");
        let rows = packed.len() / width;
        if rows == 0 {
            return Ok(());
        }
        let end = self
            .rows
            .checked_add(rows)
            .context("Packed sample size overflow")?;
        let mut norms = self.norms.slice(self.rows..end)?.cu_deviceptr();
        let data = DeviceBuffer::from_host(&self.stream, packed)?;
        let mut input = data.cu_deviceptr();
        let mut weights = self.weights.cu_deviceptr();
        let mut sums = self.sums.cu_deviceptr();
        let mut dim = self.dim;
        let mut nbits = self.nbits;
        // SAFETY: the kernel reads complete packed rows and initializes the
        // corresponding disjoint norm slice on this stream.
        unsafe {
            launch(
                &self.observe,
                &self.stream,
                u32::try_from(rows)?,
                LANES,
                &mut [
                    arg(&mut input),
                    arg(&mut weights),
                    arg(&mut sums),
                    arg(&mut norms),
                    arg(&mut dim),
                    arg(&mut nbits),
                ],
            )?;
            data.drop_async(&self.stream)?;
        }
        self.rows = end;
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<Option<(Vec<f32>, f32)>> {
        if self.rows == 0 {
            return Ok(None);
        }
        let rank = self.rows - self.rows / 4 - 1;
        let mut ranks = NormRanks::new(&self.stream, &self.module, [rank; 2])?;
        ranks.scan(|ranks, shift| ranks.observe(self.norms.cu_deviceptr(), self.rows, shift))?;
        let threshold = ranks.threshold(-1.0, 0.0, 0, self.rows)?;

        // SAFETY: the means kernel writes one result per dimension.
        let mean =
            unsafe { DeviceBuffer::<f32>::uninitialized_async(&self.stream, self.dim as usize)? };
        let mut src = self.sums.cu_deviceptr();
        let mut dst = mean.cu_deviceptr();
        let mut dim = self.dim;
        let mut rows = u32::try_from(self.rows)?;
        unsafe {
            launch(
                &self.module.load_function("xtr_codec_means")?,
                &self.stream,
                dim.div_ceil(LANES),
                LANES,
                &mut [arg(&mut src), arg(&mut dst), arg(&mut dim), arg(&mut rows)],
            )?;
        }
        Ok(Some((mean.to_host_vec(&self.stream)?, threshold)))
    }
}

pub(crate) struct OutlierMask {
    stream: Arc<CudaStream>,
    function: Function,
}

impl OutlierMask {
    pub(crate) fn new(ordinal: usize) -> Result<Self> {
        let (context, module) = load_packed_module(ordinal)?;
        Ok(Self {
            stream: context.new_stream()?,
            function: module.load_function("xtr_select_outliers")?,
        })
    }

    pub(crate) fn select(&self, norms: &[u8], mut threshold: f32) -> Result<Vec<u8>> {
        ensure!(
            norms.len() % size_of::<f32>() == 0,
            "Invalid residual norm block"
        );
        let count = norms.len() / size_of::<f32>();
        if count == 0 {
            return Ok(Vec::new());
        }
        let input = DeviceBuffer::from_host(&self.stream, norms)?;
        // SAFETY: the predicate kernel initializes one flag for each norm.
        let output = unsafe { DeviceBuffer::<u8>::uninitialized_async(&self.stream, count)? };
        let mut src = input.cu_deviceptr();
        let mut dst = output.cu_deviceptr();
        let mut rows = count as u64;
        unsafe {
            launch(
                &self.function,
                &self.stream,
                u32::try_from(count.div_ceil(LANES as usize))?,
                LANES,
                &mut [
                    arg(&mut src),
                    arg(&mut dst),
                    arg(&mut rows),
                    arg(&mut threshold),
                ],
            )?;
        }
        Ok(output.to_host_vec(&self.stream)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::{codec_stats::nearest_rank_75, residual::decode_packed_bytes};

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn device_recalibration_matches_chunked_cpu_statistics() -> Result<()> {
        for nbits in [1, 2, 4] {
            let dim = 136;
            let width = dim / (8 / usize::from(nbits));
            let rows = 33;
            let bytes = (0..rows * width)
                .map(|i| (i * 13 + i / 17) as u8)
                .collect::<Vec<_>>();
            let weights = (0..1 << nbits)
                .map(|i| i as f32 * 0.125 - 0.5)
                .collect::<Vec<_>>();
            let decoded = decode_packed_bytes(&bytes, nbits)?;
            let mut norms = Vec::new();
            let mut sums = vec![0.0f64; dim];
            for row in decoded.chunks_exact(dim) {
                let mut squared = 0.0;
                for (&bucket, sum) in row.iter().zip(&mut sums) {
                    let residual = weights[bucket as usize];
                    squared += residual * residual;
                    *sum += f64::from(residual.abs());
                }
                norms.push(squared.sqrt());
            }
            let expected = sums
                .into_iter()
                .map(|sum| (sum / rows as f64) as f32)
                .collect::<Vec<_>>();
            let mut gpu = PackedStatistics::new(0, dim, nbits, &weights, rows)?;
            for batch in bytes.chunks(7 * width) {
                gpu.observe(batch)?;
            }
            let (means, threshold) = gpu.finish()?.unwrap();
            assert_eq!(means, expected);
            assert_eq!(threshold, nearest_rank_75(&mut norms)?);
        }
        let values = [0.25f32, 1.0, 1.5, f32::NAN];
        let bytes = values
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(OutlierMask::new(0)?.select(&bytes, 1.0)?, [0, 0, 1, 1]);
        Ok(())
    }
}
