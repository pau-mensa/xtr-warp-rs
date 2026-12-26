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
    ensure!(matches!(nbits, 2 | 4), "nbits must be 2 or 4");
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
        let threshold = select.threshold(0.0, 0.0, 0, rows)?;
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
