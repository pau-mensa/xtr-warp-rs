//! Exact CUDA MaxSim and top-k for an explicit list of passage candidates.

use super::{search::read_ranked_results, selector::ScoreRanker, CudaRuntime};
use crate::backend::cpu::search::CpuSearchResult;
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, memory::memset_d8_async, DeviceBuffer};
use std::ffi::c_void;

pub(crate) struct RerankWorkspace<'a> {
    runtime: &'a CudaRuntime,
    scores: DeviceBuffer<f32>,
}

impl<'a> RerankWorkspace<'a> {
    pub(crate) fn new(runtime: &'a CudaRuntime, documents: usize) -> Result<Self> {
        // SAFETY: the MaxSim kernel initializes each document score before top-k.
        let scores =
            unsafe { DeviceBuffer::uninitialized_async(&runtime.compute_stream, documents)? };
        Ok(Self { runtime, scores })
    }

    pub(crate) fn score(
        &self,
        queries: &DeviceBuffer<f32>,
        start_query: usize,
        tokens: usize,
        dim: usize,
        documents: &DeviceBuffer<f32>,
        offsets: &[u64],
        start_output: usize,
    ) -> Result<()> {
        let count = offsets.len() - 1;
        ensure!(
            queries.storage().context().as_ref() == self.runtime.context.as_ref()
                && documents.storage().context().as_ref() == self.runtime.context.as_ref(),
            "MaxSim buffers belong to a different CUDA context"
        );
        let blocks = u32::try_from(count)?;
        ensure!(
            blocks <= self.runtime.context.launch_limits()?.max_grid_dim().0,
            "MaxSim grid exceeds CUDA limits"
        );
        let stream = &self.runtime.compute_stream;
        if dim == 0 {
            let result = self.scores.slice(start_output..start_output + count)?;
            stream.context().bind_to_thread()?;
            // SAFETY: every zero-dimensional dot product is zero and this
            // output slice only covers the current candidate batch.
            unsafe {
                memset_d8_async(
                    result.cu_deviceptr(),
                    0,
                    result.num_bytes(),
                    stream.cu_stream(),
                )?;
            }
            return Ok(());
        }
        let device_offsets = DeviceBuffer::from_host(stream, offsets)?;
        let mut query = queries
            .slice(start_query..start_query + tokens * dim)?
            .cu_deviceptr();
        let mut offsets = device_offsets.cu_deviceptr();
        let mut docs = documents.cu_deviceptr();
        let mut scores = self
            .scores
            .slice(start_output..start_output + count)?
            .cu_deviceptr();
        let mut tokens = u32::try_from(tokens)?;
        let mut dim = u32::try_from(dim)?;
        let mut args = [
            arg(&mut query),
            arg(&mut docs),
            arg(&mut offsets),
            arg(&mut scores),
            arg(&mut tokens),
            arg(&mut dim),
        ];
        // SAFETY: validated nonempty document spans alias their packed table
        // on this stream. Every block writes one distinct document score.
        let result = unsafe {
            launch_kernel_on_stream(
                &self.runtime.maxsim,
                (blocks, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut args,
            )
        };
        if result.is_err() && stream.synchronize().is_err() {
            std::mem::forget(device_offsets);
        }
        result.context("Computing exact CUDA MaxSim")
    }

    pub(crate) fn finish(self, ids: &[i64], top_k: usize) -> Result<CpuSearchResult> {
        ensure!(
            ids.len() == self.scores.len(),
            "Candidate IDs and score counts disagree"
        );
        let stream = &self.runtime.compute_stream;
        let k = top_k.min(ids.len());
        let ranker = ScoreRanker::new(stream, u32::try_from(ids.len())?, u32::try_from(k)?)?;
        // SAFETY: the rank result kernel fills all k output entries.
        let output = unsafe { DeviceBuffer::<i64>::uninitialized_async(stream, k * 2)? };
        let ranked = ranker.rank(self.runtime, &self.scores)?;
        // SAFETY: all candidate IDs and their ranks are initialized on this
        // stream and the output has room for k PID/score pairs.
        unsafe {
            self.runtime.write_ranked_results(
                ranked,
                0,
                None,
                output.cu_deviceptr(),
                k as u32,
                k as u32,
            )?
        };
        let mut result = read_ranked_results(self.runtime, &output, 1, k)?
            .pop()
            .context("Missing CUDA MaxSim result")?;
        for slot in &mut result.passage_ids {
            *slot = ids[*slot as usize];
        }
        Ok(result)
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}
