//! Stream-ordered transfers between CUDA devices.

use anyhow::{ensure, Context, Result};
use cuda_core::{sys, DeviceBuffer, DeviceCopy, IntoResult, Stream};

pub(super) fn copy_device_prefix<T: DeviceCopy>(
    source: &DeviceBuffer<T>,
    source_stream: &Stream,
    target: &DeviceBuffer<T>,
    target_stream: &Stream,
    len: usize,
) -> Result<()> {
    ensure!(
        len <= source.len() && len <= target.len(),
        "CUDA transfer size mismatch"
    );
    ensure!(
        source.storage().context().as_ref() == source_stream.context().as_ref()
            && target.storage().context().as_ref() == target_stream.context().as_ref(),
        "CUDA transfer stream context mismatch"
    );
    let result = (|| {
        wait_for(target_stream, source_stream)?;
        // SAFETY: both buffers cover len values in their respective
        // contexts. The preceding wait makes the initialized source visible.
        unsafe {
            if source_stream.context().as_ref() == target_stream.context().as_ref() {
                sys::cuMemcpyDtoDAsync_v2(
                    target.cu_deviceptr(),
                    source.cu_deviceptr(),
                    len * size_of::<T>(),
                    target_stream.cu_stream(),
                )
            } else {
                sys::cuMemcpyPeerAsync(
                    target.cu_deviceptr(),
                    target_stream.context().cu_ctx(),
                    source.cu_deviceptr(),
                    source_stream.context().cu_ctx(),
                    len * size_of::<T>(),
                    target_stream.cu_stream(),
                )
            }
        }
        .result()
        .context("Transferring CUDA data between devices")?;
        // The source can be reused or freed after the transfer on the target.
        wait_for(source_stream, target_stream)
    })();
    if result.is_err() && target_stream.synchronize().is_err() {
        std::mem::forget((source.storage().clone(), target.storage().clone()));
    }
    result
}

fn wait_for(target: &Stream, source: &Stream) -> Result<()> {
    let event = source.record_event(None)?;
    target.context().bind_to_thread()?;
    // SAFETY: the CUDA driver supports event waits across context boundaries.
    // The stream's context is current and the recorded event is live.
    unsafe { sys::cuStreamWaitEvent(target.cu_stream(), event.cu_event(), 0) }
        .result()
        .context("Ordering cross-device CUDA streams")
}
