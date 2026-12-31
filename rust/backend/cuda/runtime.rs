use super::dense::DenseKernels;
use super::query::QueryKernels;
use super::refine::RefineKernels;
use super::residual::ScoringKernels;
use super::scoring::RangeScoringKernels;
use super::search::SearchKernels;
use super::selector::SelectionKernels;
use anyhow::{ensure, Context as _, Result};
use cuda_core::{
    launch_kernel_on_stream, CudaContext, CudaStream, DeviceBuffer, Function, IntoResult, Module,
};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const BLOCK_SIZE: u32 = 256;
const FREE_BYTES_CACHE_TTL: Duration = Duration::from_millis(100);
const PACKED_KERNELS: &[u8] = include_bytes!("artifacts/packed.ptx");

/// Query the CUDA driver lazily, so CPU-only callers need no driver.
pub fn cuda_device_count() -> Result<usize> {
    Ok(usize::try_from(
        CudaContext::device_count().context("Querying CUDA devices")?,
    )?)
}

pub fn cuda_free_bytes(ordinal: usize) -> Result<usize> {
    let context = CudaContext::new(ordinal)?;
    free_bytes(&context)
}

fn free_bytes(context: &CudaContext) -> Result<usize> {
    context.bind_to_thread()?;
    let mut free = 0;
    let mut total = 0;
    // SAFETY: the CUDA context is current and both size outputs are valid.
    unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) }.result()?;
    Ok(free)
}

fn query_sm_count(context: &CudaContext) -> u32 {
    if context.bind_to_thread().is_err() {
        return 64;
    }
    let mut dev: cuda_core::sys::CUdevice = 0;
    let mut sms: i32 = 0;
    // SAFETY: context is current; cuCtxGetDevice and cuDeviceGetAttribute write valid scalar outputs.
    unsafe {
        if cuda_core::sys::cuCtxGetDevice(&mut dev) == cuda_core::sys::cudaError_enum_CUDA_SUCCESS
            && cuda_core::sys::cuDeviceGetAttribute(
                &mut sms,
                cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                dev,
            ) == cuda_core::sys::cudaError_enum_CUDA_SUCCESS
            && sms > 0
        {
            return sms as u32;
        }
    }
    64
}

pub fn cuda_device_name(ordinal: usize) -> Result<String> {
    Ok(CudaContext::new(ordinal)?.name()?)
}

pub(super) fn load_packed_module(ordinal: usize) -> Result<(Arc<CudaContext>, Arc<Module>)> {
    let context =
        CudaContext::new(ordinal).with_context(|| format!("Initializing CUDA device {ordinal}"))?;
    let (major, minor) = context.compute_capability()?;
    ensure!(
        major >= 8,
        "CUDA device {ordinal} has compute capability {major}.{minor}; sm_80 or newer is required"
    );
    let module = context
        .load_module_from_image(PACKED_KERNELS)
        .context("Loading embedded packed-residual PTX")?;
    Ok((context, module))
}

/// Context and streams owned by one device runtime. The function handles keep
/// their compiled module alive until the runtime and all work have completed.
pub struct CudaRuntime {
    pub(super) context: Arc<CudaContext>,
    pub(super) sm_count: u32,
    free_bytes_cache: Mutex<Option<(Instant, usize)>>,
    pub(super) compute_stream: Arc<CudaStream>,
    pub(super) copy_stream: Arc<CudaStream>,
    decode_1bit: Function,
    decode_2bit: Function,
    decode_4bit: Function,
    pub(super) scoring: ScoringKernels,
    pub(super) dense: DenseKernels,
    pub(super) selection: SelectionKernels,
    pub(super) prepare_ranges: Function,
    pub(super) range_scoring: RangeScoringKernels,
    pub(super) search: SearchKernels,
    pub(super) refine: RefineKernels,
    pub(super) query: QueryKernels,
    #[cfg(feature = "native-python")]
    pub(super) maxsim: Function,
}

impl CudaRuntime {
    pub fn new(ordinal: usize) -> Result<Self> {
        let (context, module) = load_packed_module(ordinal)?;
        let decode_1bit = module
            .load_function("xtr_decode_1bit")
            .context("Resolving 1-bit decode kernel")?;
        let decode_2bit = module
            .load_function("xtr_decode_2bit")
            .context("Resolving 2-bit decode kernel")?;
        let decode_4bit = module
            .load_function("xtr_decode_4bit")
            .context("Resolving 4-bit decode kernel")?;
        let scoring = ScoringKernels::load(&module).context("Resolving packed scoring kernels")?;
        let dense = DenseKernels::load(&module).context("Resolving dense centroid kernels")?;
        let selection =
            SelectionKernels::load(&module).context("Resolving centroid selection kernels")?;
        let prepare_ranges = module.load_function("xtr_prepare_posting_ranges")?;
        let range_scoring = RangeScoringKernels::load(&module)?;
        let search = SearchKernels::load(&module)?;
        let refine = RefineKernels::load(&module).context("Resolving Stage-2 refine kernels")?;
        let query = QueryKernels::load(&module)?;
        #[cfg(feature = "native-python")]
        let maxsim = module.load_function("xtr_rerank_maxsim")?;
        let compute_stream = context.new_stream()?;
        let copy_stream = context.new_stream()?;
        let sm_count = query_sm_count(&context);
        Ok(Self {
            context,
            sm_count,
            free_bytes_cache: Mutex::new(None),
            compute_stream,
            copy_stream,
            decode_1bit,
            decode_2bit,
            decode_4bit,
            scoring,
            dense,
            selection,
            prepare_ranges,
            range_scoring,
            search,
            refine,
            query,
            #[cfg(feature = "native-python")]
            maxsim,
        })
    }

    pub fn ordinal(&self) -> usize {
        self.context.ordinal()
    }

    pub(super) fn free_bytes(&self) -> Result<usize> {
        let free = free_bytes(&self.context)?;
        if let Ok(mut guard) = self.free_bytes_cache.lock() {
            *guard = Some((Instant::now(), free));
        }
        Ok(free)
    }

    /// Return a briefly cached `cuMemGetInfo_v2` estimate to avoid the ~300us
    /// driver ioctl on every low-latency search; OOM retry refreshes uncached.
    pub(super) fn cached_free_bytes(&self) -> Result<usize> {
        if let Ok(guard) = self.free_bytes_cache.lock() {
            if let Some((at, free)) = *guard {
                if at.elapsed() < FREE_BYTES_CACHE_TTL {
                    return Ok(free);
                }
            }
        }
        self.free_bytes()
    }

    /// Borrow the native consumption stream handle for an interop producer.
    /// The borrowed handle remains valid while the runtime lives.
    pub fn compute_stream_handle(&self) -> usize {
        self.compute_stream.cu_stream() as usize
    }

    #[cfg(feature = "native-python")]
    pub(crate) fn query_input_stream(&self, ordinal: usize) -> Result<Arc<CudaStream>> {
        if ordinal == self.ordinal() {
            Ok(self.compute_stream.clone())
        } else {
            Ok(CudaContext::new(ordinal)?.new_stream()?)
        }
    }

    #[cfg(feature = "native-python")]
    pub(crate) fn synchronize_queries(&self) -> Result<()> {
        Ok(self.compute_stream.synchronize()?)
    }

    /// Expand the packed bytes to bucket IDs. The input and result are owned
    /// through the event-ordered device-to-host copy before returning.
    pub fn decode_packed_bytes(&mut self, packed: &[u8], nbits: u8) -> Result<Vec<u8>> {
        let function = match nbits {
            1 => &self.decode_1bit,
            2 => &self.decode_2bit,
            4 => &self.decode_4bit,
            _ => anyhow::bail!("nbits must be 1, 2, or 4"),
        };
        if packed.is_empty() {
            return Ok(Vec::new());
        }
        let mut count =
            u32::try_from(packed.len()).context("Packed byte count exceeds kernel ABI")?;
        let output_len = packed
            .len()
            .checked_mul(8 / usize::from(nbits))
            .context("Decoded size overflow")?;
        let grid = count.div_ceil(BLOCK_SIZE);
        let input = DeviceBuffer::from_host(&self.compute_stream, packed)?;
        let output = DeviceBuffer::<u8>::zeroed(&self.compute_stream, output_len)?;
        let mut input_ptr = input.cu_deviceptr();
        let mut output_ptr = output.cu_deviceptr();
        let mut args = [
            std::ptr::from_mut(&mut input_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut output_ptr).cast::<c_void>(),
            std::ptr::from_mut(&mut count).cast::<c_void>(),
        ];
        let result = (|| -> Result<Vec<u8>> {
            // SAFETY: the three parameters match the generated PTX ABI (two
            // u64 device pointers and a u32 byte count). Both allocations are
            // private to this call, correctly sized and on this context. Each
            // thread reads one byte and writes a disjoint output range.
            unsafe {
                launch_kernel_on_stream(
                    function,
                    (grid, 1, 1),
                    (BLOCK_SIZE, 1, 1),
                    0,
                    &self.compute_stream,
                    &mut args,
                )
            }
            .context("Launching packed-residual decode kernel")?;
            let finished = self.compute_stream.record_event(None)?;
            self.copy_stream.wait(&finished)?;
            Ok(output.to_host_vec(&self.copy_stream)?)
        })();
        if result.is_err() && self.compute_stream.synchronize().is_err() {
            // Completion could not be established. Retain allocations and
            // executable code rather than releasing resources still in use.
            std::mem::forget((input, output, function.clone(), self.compute_stream.clone()));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::residual::decode_packed_bytes;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn driver_reports_invalid_module_and_missing_function() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        assert!(ctx.load_module_from_image(b"invalid PTX").is_err());
        let module = ctx.load_module_from_image(PACKED_KERNELS)?;
        assert!(module.load_function("xtr_missing_kernel").is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn decode_matches_cpu_for_every_byte() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        for nbits in [1, 2, 4] {
            for len in [0, 1, 255, 256, 257, 1025] {
                let packed: Vec<u8> = (0..len).map(|i| i as u8).collect();
                assert_eq!(
                    runtime.decode_packed_bytes(&packed, nbits)?,
                    decode_packed_bytes(&packed, nbits)?
                );
            }
        }
        assert!(runtime.decode_packed_bytes(&[0], 3).is_err());
        Ok(())
    }
}
