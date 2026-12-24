//! Native candidate transfers between the primary contexts used by Torch.

use anyhow::{anyhow, ensure, Context, Result};
use cuda_core::{
    completion::retain_until_complete,
    memory::{memcpy_dtoh_async, memcpy_htod_async},
    peer, sys, CudaContext, Event, IntoResult, PinnedHostBuffer, Stream,
};
use std::sync::{Arc, Mutex};
use tch::{Device, Tensor};

const STAGING_BYTES: usize = 4 * 1024 * 1024;

enum TransferPath {
    Peer,
    Staged(Mutex<Option<Staging>>),
}

pub(crate) struct ShardTransfer {
    source: Arc<CudaContext>,
    target: Arc<CudaContext>,
    path: TransferPath,
}

impl ShardTransfer {
    pub(super) fn new(
        source: Arc<CudaContext>,
        target: Arc<CudaContext>,
        force_staging: bool,
    ) -> Result<Self> {
        let peer_enabled = if !force_staging
            && source.as_ref() != target.as_ref()
            && peer::can_access_peer(&target, &source)?
        {
            match peer::enable_peer_access(&target, &source) {
                Ok(()) => true,
                Err(err)
                    if matches!(
                        err.0,
                        sys::cudaError_enum_CUDA_ERROR_PEER_ACCESS_UNSUPPORTED
                            | sys::cudaError_enum_CUDA_ERROR_TOO_MANY_PEERS
                    ) =>
                {
                    false
                },
                Err(err) => return Err(err.into()),
            }
        } else {
            false
        };
        let path = if peer_enabled {
            TransferPath::Peer
        } else {
            TransferPath::Staged(Mutex::new(None))
        };
        Ok(Self {
            source,
            target,
            path,
        })
    }

    /// Enqueue a copy on the target's current Torch stream.
    ///
    /// # Safety
    /// Source writes must be complete before this call, and the source must
    /// remain immutable through the copy. The target stream must be the current
    /// Torch stream on its device, which owns the new allocation.
    pub(crate) unsafe fn copy(
        self: &Arc<Self>,
        source: &Tensor,
        stream: &Stream,
    ) -> Result<Tensor> {
        ensure!(
            source.device() == Device::Cuda(self.source.ordinal()) && source.is_contiguous(),
            "Invalid CUDA shard transfer source"
        );
        ensure!(
            stream.context().as_ref() == self.target.as_ref(),
            "CUDA shard transfer target context mismatch"
        );
        let bytes = source
            .numel()
            .checked_mul(source.kind().elt_size_in_bytes())
            .context("CUDA shard copy length overflow")?;
        let target = Tensor::f_empty(
            source.size(),
            (source.kind(), Device::Cuda(self.target.ordinal())),
        )?;
        if bytes == 0 {
            return Ok(target);
        }
        let src = source.data_ptr() as u64;
        let dst = target.data_ptr() as u64;
        src.checked_add(bytes as u64)
            .context("CUDA source pointer overflow")?;
        dst.checked_add(bytes as u64)
            .context("CUDA target pointer overflow")?;

        match &self.path {
            TransferPath::Peer => {
                self.target.bind_to_thread()?;
                // SAFETY: Both contiguous tensors own their respective
                // allocations and the target stream belongs to its context.
                let copied = unsafe {
                    sys::cuMemcpyPeerAsync(
                        dst,
                        self.target.cu_ctx(),
                        src,
                        self.source.cu_ctx(),
                        bytes,
                        stream.cu_stream(),
                    )
                }
                .result();
                let retained = retain_until_complete(
                    (source.shallow_clone(), target.shallow_clone(), self.clone()),
                    stream,
                );
                copied.context("Copying CUDA shard over peer access")?;
                retained.context("Retaining peer transfer buffers")?;
            },
            TransferPath::Staged(cache) => {
                let mut staging = cache
                    .lock()
                    .map_err(|_| anyhow!("CUDA staging lock poisoned"))?;
                if staging.is_none() {
                    *staging = Some(Staging::new(&self.source, &self.target)?);
                }
                let state = staging.as_mut().unwrap();
                // SAFETY: Source/destination tensors cover the byte ranges.
                // The slots are exclusively scheduled under this cache lock.
                let copied = unsafe { state.copy(src, dst, bytes, stream) };
                if let Err(error) = copied {
                    let source_done = state.source.synchronize().is_ok();
                    let target_done = stream.synchronize().is_ok();
                    // A partially submitted copy can leave a slot without a
                    // completion event. Discard its state after draining.
                    let previous = staging.take();
                    if !source_done || !target_done {
                        std::mem::forget((previous, source.shallow_clone(), target, self.clone()));
                    }
                    return Err(error).context("Staging CUDA shard through pinned host memory");
                }
                retain_until_complete(
                    (
                        source.shallow_clone(),
                        target.shallow_clone(),
                        self.clone(),
                        state.slots.each_ref().map(|slot| slot.bytes.clone()),
                    ),
                    stream,
                )
                .context("Retaining staged transfer buffers")?;
            },
        }
        Ok(target)
    }
}

struct Slot {
    bytes: Arc<PinnedHostBuffer<u8>>,
    filled: Event,
    released: Event,
    used: bool,
}

impl Slot {
    fn new(source: &Arc<CudaContext>, target: &Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            bytes: Arc::new(PinnedHostBuffer::zeroed(source, STAGING_BYTES)?),
            filled: source.new_event_with_flags(None)?,
            released: target.new_event_with_flags(None)?,
            used: false,
        })
    }
}

struct Staging {
    source: Arc<Stream>,
    slots: [Slot; 2],
    next: usize,
}

impl Staging {
    fn new(source: &Arc<CudaContext>, target: &Arc<CudaContext>) -> Result<Self> {
        Ok(Self {
            source: source.new_stream()?,
            slots: [Slot::new(source, target)?, Slot::new(source, target)?],
            next: 0,
        })
    }

    unsafe fn copy(&mut self, src: u64, dst: u64, bytes: usize, target: &Stream) -> Result<()> {
        for offset in (0..bytes).step_by(STAGING_BYTES) {
            let count = STAGING_BYTES.min(bytes - offset);
            let slot_index = self.next;
            self.next = (self.next + 1) % self.slots.len();
            let slot = &mut self.slots[slot_index];
            if slot.used {
                wait_across_contexts(&self.source, &slot.released)?;
            }
            self.source.context().bind_to_thread()?;
            unsafe {
                memcpy_dtoh_async(
                    slot.bytes.as_ptr().cast_mut(),
                    src + offset as u64,
                    count,
                    self.source.cu_stream(),
                )?;
            }
            slot.filled.record(&self.source)?;
            wait_across_contexts(target, &slot.filled)?;
            unsafe {
                memcpy_htod_async(
                    dst + offset as u64,
                    slot.bytes.as_ptr(),
                    count,
                    target.cu_stream(),
                )?;
            }
            slot.released.record(target)?;
            slot.used = true;
        }
        Ok(())
    }
}

fn wait_across_contexts(stream: &Stream, event: &Event) -> Result<()> {
    stream.context().bind_to_thread()?;
    // SAFETY: CUDA supports a stream waiting on an event recorded in another
    // context. Each wait captures the most recent record at submission time,
    // allowing the two staging slots to reuse their events safely.
    unsafe { sys::cuStreamWaitEvent(stream.cu_stream(), event.cu_event(), 0) }.result()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::{legacy::borrow_current_stream, legacy_runtime::NativeCudaDevices};
    use crate::utils::cuda_stream::{set_current_stream, CudaStream, SavedStream};

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU and CUDA Torch"]
    fn pinned_slots_reuse_across_chunks_and_target_streams() -> Result<()> {
        let devices = NativeCudaDevices::default();
        let target_ordinal = usize::from(CudaContext::device_count()? > 1);
        let source = devices.get(0)?;
        let target = devices.get(target_ordinal)?;
        let transfer = target.shard_transfer(&source, true)?;
        assert!(Arc::ptr_eq(
            &transfer,
            &target.shard_transfer(&source, true)?
        ));

        let len = STAGING_BYTES / size_of::<i64>() * 2 + 17;
        let first: Vec<_> = (0..len).map(|i| (i as i64) << 32 | i as i64).collect();
        let second: Vec<_> = first.iter().rev().map(|&pid| -pid).collect();
        let first_src = Tensor::from_slice(&first).to_device(Device::Cuda(0));
        let second_src = Tensor::from_slice(&second).to_device(Device::Cuda(0));
        tch::Cuda::synchronize(0);

        let _saved = SavedStream::save(target_ordinal as i32);
        let first_lane = CudaStream::from_pool(target_ordinal as i32, false);
        let second_lane = CudaStream::from_pool(target_ordinal as i32, false);
        set_current_stream(&first_lane);
        let stream = borrow_current_stream(&target.context)?;
        let first_out = unsafe { transfer.copy(&first_src, &stream)? };
        set_current_stream(&second_lane);
        let stream = borrow_current_stream(&target.context)?;
        let second_out = unsafe { transfer.copy(&second_src, &stream)? };
        drop((first_src, second_src, transfer));
        let received: Vec<i64> = second_out.to_device(Device::Cpu).try_into()?;
        assert_eq!(received, second);
        set_current_stream(&first_lane);
        let received: Vec<i64> = first_out.to_device(Device::Cpu).try_into()?;
        assert_eq!(received, first);
        Ok(())
    }
}
