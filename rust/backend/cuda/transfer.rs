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
    // SAFETY: the checked ranges and stream contexts match both allocations.
    let result = unsafe {
        copy_device_ptr(
            source.cu_deviceptr(),
            source_stream,
            target.cu_deviceptr(),
            target_stream,
            len * size_of::<T>(),
        )
    };
    if result.is_err() && target_stream.synchronize().is_err() {
        std::mem::forget((source.storage().clone(), target.storage().clone()));
    }
    result
}

/// The caller owns both CUDA address ranges until the copy completes.
pub(super) unsafe fn copy_device_ptr(
    source: u64,
    source_stream: &Stream,
    target: u64,
    target_stream: &Stream,
    bytes: usize,
) -> Result<()> {
    wait_for(target_stream, source_stream)?;
    // SAFETY: the caller guarantees both ranges cover bytes and match their
    // stream's context. The source stream ordered its producer before the wait.
    unsafe {
        if source_stream.context().as_ref() == target_stream.context().as_ref() {
            sys::cuMemcpyDtoDAsync_v2(target, source, bytes, target_stream.cu_stream())
        } else {
            sys::cuMemcpyPeerAsync(
                target,
                target_stream.context().cu_ctx(),
                source,
                source_stream.context().cu_ctx(),
                bytes,
                target_stream.cu_stream(),
            )
        }
    }
    .result()
    .context("Transferring CUDA data between streams")?;
    // The source can be reused or freed after the transfer on the target.
    wait_for(source_stream, target_stream)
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
