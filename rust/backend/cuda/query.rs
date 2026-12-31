//! Prepare host or device queries for CUDA selection.

use super::CudaRuntime;
#[cfg(feature = "native-python")]
use anyhow::Context;
use anyhow::{ensure, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, DeviceCopy, Function, Module, Stream};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

pub(super) struct QueryKernels {
    mask: Function,
    householder: Function,
    #[cfg(feature = "native-python")]
    pole_stats: Function,
    #[cfg(feature = "native-python")]
    convert: Function,
}

impl QueryKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            mask: module.load_function("xtr_mask_query_tokens")?,
            householder: module.load_function("xtr_householder_query")?,
            #[cfg(feature = "native-python")]
            pole_stats: module.load_function("xtr_query_pole_stats")?,
            #[cfg(feature = "native-python")]
            convert: module.load_function("xtr_convert_query")?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn householder(
        &self,
        stream: &Arc<Stream>,
        input_ptr: u64,
        w: &DeviceBuffer<f32>,
        out_tan: &DeviceBuffer<f32>,
        out_alpha: &DeviceBuffer<f32>,
        tokens: u32,
        mut dim: u32,
        mut sign: f32,
    ) -> Result<()> {
        if tokens == 0 {
            return Ok(());
        }
        let mut src = input_ptr;
        let mut w_ptr = w.cu_deviceptr();
        let mut tan_ptr = out_tan.cu_deviceptr();
        let mut alpha_ptr = out_alpha.cu_deviceptr();
        let mut args = [
            arg(&mut src),
            arg(&mut w_ptr),
            arg(&mut tan_ptr),
            arg(&mut alpha_ptr),
            arg(&mut dim),
            arg(&mut sign),
        ];
        unsafe {
            launch_kernel_on_stream(
                &self.householder,
                (tokens, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )?
        };
        Ok(())
    }

    #[cfg(feature = "native-python")]
    pub(super) fn pole_stats(
        &self,
        stream: &Arc<Stream>,
        queries: &DeviceBuffer<f32>,
        pole: &DeviceBuffer<f32>,
        tokens: u32,
        mut dim: u32,
    ) -> Result<(Vec<f32>, Vec<bool>)> {
        let len = tokens as usize;
        if len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        // SAFETY: the kernel writes every entry on this stream before readback.
        let out_rq = unsafe { DeviceBuffer::<f32>::uninitialized_async(stream, len)? };
        let out_active = unsafe { DeviceBuffer::<u8>::uninitialized_async(stream, len)? };
        let mut q_ptr = queries.cu_deviceptr();
        let mut pole_ptr = pole.cu_deviceptr();
        let mut rq_ptr = out_rq.cu_deviceptr();
        let mut act_ptr = out_active.cu_deviceptr();
        let mut args = [
            arg(&mut q_ptr),
            arg(&mut pole_ptr),
            arg(&mut rq_ptr),
            arg(&mut act_ptr),
            arg(&mut dim),
        ];
        unsafe {
            launch_kernel_on_stream(
                &self.pole_stats,
                (tokens, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut args,
            )?
        };
        let r_q = out_rq.to_host_vec(stream)?;
        let active = out_active
            .to_host_vec(stream)?
            .into_iter()
            .map(|v| v != 0)
            .collect();
        Ok((r_q, active))
    }

    pub(super) fn mask(
        &self,
        stream: &Arc<Stream>,
        queries: &DeviceBuffer<f32>,
        tokens: u32,
        mut dim: u32,
        mask: &DeviceBuffer<u8>,
    ) -> Result<()> {
        let mut source = queries.cu_deviceptr();
        let mut target = mask.cu_deviceptr();
        let mut args = [arg(&mut source), arg(&mut target), arg(&mut dim)];
        unsafe {
            launch_kernel_on_stream(&self.mask, (tokens, 1, 1), (32, 1, 1), 0, stream, &mut args)?
        };
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum QueryInput<'a> {
    Host(&'a [f32]),
    #[cfg(feature = "native-python")]
    Device(&'a DeviceBuffer<f32>, &'a Stream),
}

impl QueryInput<'_> {
    pub(super) fn len(self) -> usize {
        match self {
            Self::Host(input) => input.len(),
            #[cfg(feature = "native-python")]
            Self::Device(input, _) => input.len(),
        }
    }

    pub(super) fn check(self) -> Result<()> {
        match self {
            Self::Host(queries) => ensure!(
                queries.iter().all(|v| v.is_finite()),
                "Query values must be finite"
            ),
            #[cfg(feature = "native-python")]
            Self::Device(_, _) => (),
        }
        Ok(())
    }

    pub(super) fn on_device(
        self,
        runtime: &CudaRuntime,
        range: Range<usize>,
        upload: Option<&DeviceBuffer<f32>>,
    ) -> Result<DeviceBuffer<f32>> {
        match self {
            Self::Host(queries) => match upload {
                Some(buffer) => upload_prefix(runtime, buffer, &queries[range]),
                None => Ok(DeviceBuffer::from_host(
                    &runtime.compute_stream,
                    &queries[range],
                )?),
            },
            #[cfg(feature = "native-python")]
            Self::Device(input, source_stream) => {
                let view = input.slice(range)?;
                // SAFETY: the prepared query owns initialized FP32 values.
                let input =
                    unsafe { DeviceBuffer::from_storage_copy(view.storage().clone(), view.len())? };
                if input.storage().context().as_ref() == runtime.context.as_ref() {
                    return Ok(input);
                }
                let copy = match upload {
                    // SAFETY: the request's staging buffer is zero-initialized.
                    Some(buffer) => unsafe { buffer_prefix(buffer, input.len())? },
                    // SAFETY: the transfer fills the full allocation on its stream.
                    None => unsafe {
                        DeviceBuffer::uninitialized_async(&runtime.compute_stream, input.len())?
                    },
                };
                super::transfer::copy_device_prefix(
                    &input,
                    source_stream,
                    &copy,
                    &runtime.compute_stream,
                    input.len(),
                )?;
                Ok(copy)
            },
        }
    }
}

/// The prefix must be initialized before any consumer reads it.
pub(super) unsafe fn buffer_prefix<T: DeviceCopy>(
    buffer: &DeviceBuffer<T>,
    len: usize,
) -> Result<DeviceBuffer<T>> {
    let view = buffer.slice(0..len)?;
    Ok(unsafe { DeviceBuffer::from_storage_copy(view.storage().clone(), len)? })
}

pub(super) fn upload_prefix<T: DeviceCopy>(
    runtime: &CudaRuntime,
    buffer: &DeviceBuffer<T>,
    values: &[T],
) -> Result<DeviceBuffer<T>> {
    // SAFETY: the staging buffer was zero-initialized. Its raw readers
    // and this upload are all ordered on the same stream.
    let mut prefix = unsafe { buffer_prefix(buffer, values.len())? };
    prefix.copy_from_host(&runtime.compute_stream, values)?;
    Ok(prefix)
}

#[cfg(feature = "native-python")]
pub(crate) struct PreparedQueries {
    pub(crate) values: DeviceBuffer<f32>,
    invalid: DeviceBuffer<u32>,
}

#[cfg(feature = "native-python")]
#[derive(Clone, Copy)]
pub(crate) enum QueryFormat {
    F32,
    F16,
    F64,
    Bf16,
}

#[cfg(feature = "native-python")]
impl QueryFormat {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

#[cfg(feature = "native-python")]
impl PreparedQueries {
    pub(crate) fn new(runtime: &CudaRuntime, len: usize) -> Result<Self> {
        Ok(Self {
            values: DeviceBuffer::zeroed(&runtime.compute_stream, len)?,
            invalid: DeviceBuffer::zeroed(&runtime.compute_stream, 1)?,
        })
    }

    pub(crate) fn append_host(
        &self,
        runtime: &CudaRuntime,
        start: usize,
        input: &[f32],
        round_half: bool,
    ) -> Result<()> {
        let device = DeviceBuffer::from_host(&runtime.compute_stream, input)?;
        // SAFETY: this FP32 device allocation belongs to the compute stream.
        unsafe {
            self.append_device(
                runtime,
                start,
                device.cu_deviceptr(),
                input.len(),
                QueryFormat::F32,
                &runtime.compute_stream,
                round_half,
            )
        }
    }

    /// The caller retains the input until completion on the CUDA runtime.
    pub(crate) unsafe fn append_device(
        &self,
        runtime: &CudaRuntime,
        start: usize,
        source: u64,
        len: usize,
        format: QueryFormat,
        source_stream: &Stream,
        round_half: bool,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let stream = &runtime.compute_stream;
        let width = format.width();
        let end = start
            .checked_add(len)
            .context("CUDA query offset overflow")?;
        let mut dst = self.values.slice(start..end)?.cu_deviceptr();
        let source_copy;
        let mut src = if stream.cu_stream() == source_stream.cu_stream() {
            source
        } else {
            let bytes = len.checked_mul(width).context("CUDA query size overflow")?;
            // SAFETY: this byte buffer is filled before the conversion kernel uses it.
            source_copy = unsafe { DeviceBuffer::<u8>::uninitialized_async(stream, bytes)? };
            unsafe {
                super::transfer::copy_device_ptr(
                    source,
                    source_stream,
                    source_copy.cu_deviceptr(),
                    stream,
                    bytes,
                )?;
            }
            source_copy.cu_deviceptr()
        };
        let mut invalid = self.invalid.cu_deviceptr();
        let mut count = u64::try_from(len)?;
        let mut format = format as u32;
        let mut half = u32::from(round_half);
        let mut args = [
            arg(&mut src),
            arg(&mut dst),
            arg(&mut invalid),
            arg(&mut count),
            arg(&mut format),
            arg(&mut half),
        ];
        let grid = u32::try_from(len.div_ceil(256))?;
        ensure!(
            grid <= runtime.context.launch_limits()?.max_grid_dim().0,
            "CUDA query exceeds grid limits"
        );
        // SAFETY: source spans len elements of the stated format, and the
        // destination and validation flag belong to this stream.
        unsafe {
            launch_kernel_on_stream(
                &runtime.query.convert,
                (grid, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )?
        };
        Ok(())
    }

    pub(crate) fn check(&self, runtime: &CudaRuntime) -> Result<()> {
        ensure!(
            self.invalid.to_host_vec(&runtime.compute_stream)?[0] == 0,
            "Query values must be finite"
        );
        Ok(())
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}
