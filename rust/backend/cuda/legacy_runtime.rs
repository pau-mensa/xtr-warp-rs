//! CUDA module ownership scoped to a loaded legacy index.

use super::legacy_transfer::ShardTransfer;
use super::runtime::load_packed_module;
use crate::utils::cuda_stream::StreamPool;
use anyhow::{anyhow, Result};
use cuda_core::{CudaContext, Function, Module};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// Modules are lazy so loading a CPU or legacy-only index needs no driver.
#[derive(Default)]
pub(crate) struct NativeCudaDevices {
    devices: Mutex<HashMap<usize, Arc<NativeDeviceRuntime>>>,
}

impl NativeCudaDevices {
    pub(crate) fn get(&self, ordinal: usize) -> Result<Arc<NativeDeviceRuntime>> {
        let mut devices = self
            .devices
            .lock()
            .map_err(|_| anyhow!("CUDA device cache lock poisoned"))?;
        if let Some(device) = devices.get(&ordinal) {
            return Ok(device.clone());
        }
        let device = Arc::new(NativeDeviceRuntime::new(ordinal)?);
        devices.insert(ordinal, device.clone());
        Ok(device)
    }

    pub(crate) fn existing(&self, ordinal: usize) -> Result<Option<Arc<NativeDeviceRuntime>>> {
        let devices = self
            .devices
            .lock()
            .map_err(|_| anyhow!("CUDA device cache lock poisoned"))?;
        Ok(devices.get(&ordinal).cloned())
    }
}

/// A single primary context and embedded module shared by all native stages
/// and search requests on this device. Function handles retain the executable
/// independently of this cache if a queued launch outlives the loaded index.
pub(crate) struct NativeDeviceRuntime {
    pub(crate) context: Arc<CudaContext>,
    module: Arc<Module>,
    functions: Mutex<HashMap<String, Function>>,
    pub(crate) max_grid: (u32, u32, u32),
    scoring_streams: Mutex<Option<Arc<StreamPool>>>,
    shard_streams: Mutex<Option<Arc<StreamPool>>>,
    shard_transfers: Mutex<HashMap<(usize, bool), Arc<ShardTransfer>>>,
}

impl NativeDeviceRuntime {
    pub(crate) fn new(ordinal: usize) -> Result<Self> {
        let (context, module) = load_packed_module(ordinal)?;
        let max_grid = context.launch_limits()?.max_grid_dim();
        Ok(Self {
            context,
            module,
            functions: Mutex::new(HashMap::new()),
            max_grid,
            scoring_streams: Mutex::new(None),
            shard_streams: Mutex::new(None),
            shard_transfers: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn function(&self, name: &str) -> Result<Function> {
        let mut functions = self
            .functions
            .lock()
            .map_err(|_| anyhow!("CUDA function cache lock poisoned"))?;
        if let Some(function) = functions.get(name) {
            return Ok(function.clone());
        }
        let function = self.module.load_function(name)?;
        functions.insert(name.to_owned(), function.clone());
        Ok(function)
    }

    pub(crate) fn scoring_pool(&self, size: usize) -> Result<Option<Arc<StreamPool>>> {
        self.stream_pool(&self.scoring_streams, size)
    }

    pub(crate) fn shard_pool(&self, size: usize) -> Result<Option<Arc<StreamPool>>> {
        self.stream_pool(&self.shard_streams, size)
    }

    pub(crate) fn shard_transfer(
        &self,
        source: &Self,
        force_staging: bool,
    ) -> Result<Arc<ShardTransfer>> {
        let mut transfers = self
            .shard_transfers
            .lock()
            .map_err(|_| anyhow!("CUDA shard transfer cache lock poisoned"))?;
        let key = (source.context.ordinal(), force_staging);
        if let Some(transfer) = transfers.get(&key) {
            return Ok(transfer.clone());
        }
        let transfer = Arc::new(ShardTransfer::new(
            source.context.clone(),
            self.context.clone(),
            force_staging,
        )?);
        transfers.insert(key, transfer.clone());
        Ok(transfer)
    }

    fn stream_pool(
        &self,
        cached: &Mutex<Option<Arc<StreamPool>>>,
        size: usize,
    ) -> Result<Option<Arc<StreamPool>>> {
        if size == 0 {
            return Ok(None);
        }
        let mut pool = cached
            .lock()
            .map_err(|_| anyhow!("CUDA stream pool cache lock poisoned"))?;
        if let Some(existing) = pool.as_ref() {
            if existing.len() == size {
                return Ok(Some(existing.clone()));
            }
        }
        let replacement = Arc::new(StreamPool::for_device(
            i32::try_from(self.context.ordinal())?,
            size,
        ));
        *pool = Some(replacement.clone());
        Ok(Some(replacement))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn loaded_device_cache_reuses_context_module_and_functions() -> Result<()> {
        let cache = NativeCudaDevices::default();
        let (a, b) = std::thread::scope(|scope| {
            let first = scope.spawn(|| cache.get(0));
            let second = scope.spawn(|| cache.get(0));
            (first.join().unwrap(), second.join().unwrap())
        });
        let a = a?;
        let b = b?;
        assert!(Arc::ptr_eq(&a, &b));
        let decode = a.function("xtr_decode_2bit")?;
        let again = b.function("xtr_decode_2bit")?;
        assert_eq!(unsafe { decode.cu_function() }, unsafe {
            again.cu_function()
        });
        assert!(a.function("xtr_nonexistent_kernel").is_err());
        assert_eq!(
            unsafe { a.function("xtr_decode_2bit")?.cu_function() },
            unsafe { decode.cu_function() }
        );
        let separate_index = NativeCudaDevices::default();
        assert!(!Arc::ptr_eq(&a, &separate_index.get(0)?));
        let pool = a.scoring_pool(2)?.unwrap();
        assert!(Arc::ptr_eq(&pool, &b.scoring_pool(2)?.unwrap()));
        assert!(!Arc::ptr_eq(&pool, &b.shard_pool(2)?.unwrap()));
        assert!(b.scoring_pool(0)?.is_none());
        let replacement = b.scoring_pool(4)?.unwrap();
        assert_eq!(replacement.len(), 4);
        assert_eq!(pool.len(), 2);
        assert!(Arc::ptr_eq(&replacement, &a.scoring_pool(4)?.unwrap()));
        Ok(())
    }
}
