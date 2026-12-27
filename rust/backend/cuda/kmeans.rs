//! CUDA Lloyd training. Only the converged centroids leave the device.

use super::{
    assignment::{AssignmentBuffers, AssignmentKernels, AssignmentLayout, DEFAULT_SCRATCH_BYTES},
    runtime::load_packed_module,
};
use crate::backend::cpu::kmeans::LloydOptions;
use anyhow::{ensure, Context, Result};
use cuda_core::{
    launch_kernel_on_stream, memory::memset_d8_async, CudaStream, DeviceBuffer, DeviceCopy,
    Function,
};
use rand::{seq::index, Rng};

const LANES: u32 = 128;

pub(crate) fn cluster(
    ordinal: usize,
    data: &[f32],
    dim: usize,
    options: &LloydOptions,
    rng: &mut impl Rng,
) -> Result<Vec<f32>> {
    ensure!(
        dim > 0 && data.len() % dim == 0,
        "Invalid k-means data layout"
    );
    let rows = data.len() / dim;
    let count = options.count;
    ensure!(
        count > 0 && count <= rows,
        "K-means requires at least one sample per centroid"
    );
    ensure!(
        options.iterations > 0 && options.data_tile > 0 && options.centroid_tile > 0,
        "K-means iterations and tile sizes must be positive"
    );
    ensure!(
        data.iter().all(|value| value.is_finite()),
        "K-means requires finite embeddings"
    );
    let elements =
        u32::try_from(data.len()).context("CUDA k-means sample exceeds the element limit")?;
    let rows_u32 = u32::try_from(rows)?;
    let dim_u32 = u32::try_from(dim)?;
    let count_u32 = u32::try_from(count)?;
    let data_tile = options.data_tile.min(rows);
    let center_tile = options.centroid_tile.min(count);
    let (context, module) = load_packed_module(ordinal)?;
    let stream = context.new_stream()?;
    let limits = context.launch_limits()?.max_grid_dim();
    ensure!(
        elements.div_ceil(LANES) <= limits.0,
        "CUDA k-means grid exceeds device limits"
    );
    let kernels = AssignmentKernels::load(&module)?;
    let prepare = module.load_function("xtr_lloyd_prepare")?;
    let seed = module.load_function("xtr_lloyd_seed")?;
    let merge = module.load_function("xtr_lloyd_merge_assignments")?;
    let accumulate = module.load_function("xtr_lloyd_accumulate")?;
    let update = module.load_function("xtr_lloyd_update")?;
    let finish = module.load_function("xtr_lloyd_output")?;

    let layouts = (0..count)
        .step_by(center_tile)
        .map(|start| {
            AssignmentLayout::new(
                dim,
                (count - start).min(center_tile),
                limits,
                DEFAULT_SCRATCH_BYTES,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let scratch_len = layouts
        .iter()
        .map(|layout| layout.scratch_entries(data_tile))
        .max()
        .unwrap_or(0);
    let initial = index::sample(rng, rows, count)
        .iter()
        .map(|row| row as u32)
        .collect::<Vec<_>>();
    let mut seeds = DeviceBuffer::from_host(&stream, &initial)?;
    let mut replacements = vec![0u32; count];
    // SAFETY: all scratch allocations are stream-ordered. Their producers
    // initialize the ranges consumed by each subsequent kernel.
    unsafe {
        let half = DeviceBuffer::<u16>::uninitialized_async(&stream, data.len())?;
        let row_norms = DeviceBuffer::<u16>::uninitialized_async(&stream, rows)?;
        {
            let input = DeviceBuffer::from_host(&stream, data)?;
            launch(
                &prepare,
                &stream,
                rows_u32,
                &mut [
                    input.cu_deviceptr(),
                    half.cu_deviceptr(),
                    row_norms.cu_deviceptr(),
                ],
                &mut [rows_u32, dim_u32],
            )?;
            input.drop_async(&stream)?;
        }
        let centroids = DeviceBuffer::<u16>::uninitialized_async(&stream, count * dim)?;
        let center_norms = DeviceBuffer::<u16>::uninitialized_async(&stream, count)?;
        launch(
            &seed,
            &stream,
            count_u32,
            &mut [
                half.cu_deviceptr(),
                seeds.cu_deviceptr(),
                centroids.cu_deviceptr(),
                center_norms.cu_deviceptr(),
            ],
            &mut [count_u32, dim_u32],
        )?;
        let tile_scratch = DeviceBuffer::<u64>::uninitialized_async(&stream, scratch_len)?;
        let local_ids = DeviceBuffer::<i64>::uninitialized_async(&stream, data_tile)?;
        let local_scores = DeviceBuffer::<f32>::uninitialized_async(&stream, data_tile)?;
        let best_ids = DeviceBuffer::<u32>::uninitialized_async(&stream, rows)?;
        let best_scores = DeviceBuffer::<f32>::uninitialized_async(&stream, rows)?;
        let sums = DeviceBuffer::<f64>::uninitialized_async(&stream, count * dim)?;
        let counts = DeviceBuffer::<u32>::uninitialized_async(&stream, count)?;
        let changed = DeviceBuffer::<u32>::uninitialized_async(&stream, 1)?;
        for _ in 0..options.iterations {
            for (start, layout) in (0..count).step_by(center_tile).zip(&layouts) {
                let first = start as u32;
                let end = start + layout.centroid_count as usize;
                let center_rows = centroids.slice(start * dim..end * dim)?.cu_deviceptr();
                let norms = center_norms.slice(start..end)?.cu_deviceptr();
                for offset in (0..rows).step_by(data_tile) {
                    let end = (offset + data_tile).min(rows);
                    let window = end - offset;
                    let buffers = AssignmentBuffers {
                        embeddings: half.slice(offset * dim..end * dim)?.cu_deviceptr(),
                        centroids: center_rows,
                        candidates: tile_scratch.cu_deviceptr(),
                        output: local_ids.cu_deviceptr(),
                        row_norms: row_norms.slice(offset..end)?.cu_deviceptr(),
                        center_norms: norms,
                        scores: local_scores.cu_deviceptr(),
                    };
                    layout.run(&kernels, &stream, buffers, window)?;
                    launch(
                        &merge,
                        &stream,
                        window as u32,
                        &mut [
                            local_ids.cu_deviceptr(),
                            local_scores.cu_deviceptr(),
                            best_ids.slice(offset..end)?.cu_deviceptr(),
                            best_scores.slice(offset..end)?.cu_deviceptr(),
                        ],
                        &mut [window as u32, first],
                    )?;
                }
            }
            clear(&stream, &sums)?;
            clear(&stream, &counts)?;
            clear(&stream, &changed)?;
            launch(
                &accumulate,
                &stream,
                elements,
                &mut [
                    half.cu_deviceptr(),
                    best_ids.cu_deviceptr(),
                    sums.cu_deviceptr(),
                    counts.cu_deviceptr(),
                ],
                &mut [elements, dim_u32],
            )?;
            // Generate a reproducible replacement for each slot. CUDA only
            // reads the sampled row when the cluster has no members.
            for row in &mut replacements {
                *row = rng.random_range(0..rows_u32);
            }
            seeds.copy_from_host(&stream, &replacements)?;
            launch(
                &update,
                &stream,
                count_u32,
                &mut [
                    half.cu_deviceptr(),
                    seeds.cu_deviceptr(),
                    sums.cu_deviceptr(),
                    counts.cu_deviceptr(),
                    centroids.cu_deviceptr(),
                    center_norms.cu_deviceptr(),
                    changed.cu_deviceptr(),
                ],
                &mut [count_u32, dim_u32],
            )?;
            if changed.to_host_vec(&stream)?[0] == 0 {
                break;
            }
        }
        let output = DeviceBuffer::<f32>::uninitialized_async(&stream, count * dim)?;
        launch(
            &finish,
            &stream,
            count_u32,
            &mut [centroids.cu_deviceptr(), output.cu_deviceptr()],
            &mut [count_u32, dim_u32],
        )?;
        Ok(output.to_host_vec(&stream)?)
    }
}

unsafe fn launch(
    function: &Function,
    stream: &CudaStream,
    work: u32,
    pointers: &mut [u64],
    sizes: &mut [u32],
) -> Result<()> {
    let mut args = pointers
        .iter_mut()
        .map(|ptr| std::ptr::from_mut(ptr).cast())
        .chain(sizes.iter_mut().map(|size| std::ptr::from_mut(size).cast()))
        .collect::<Vec<_>>();
    unsafe {
        launch_kernel_on_stream(
            function,
            (work.div_ceil(LANES), 1, 1),
            (LANES, 1, 1),
            0,
            stream,
            &mut args,
        )
    }
    .context("Launching a CUDA Lloyd training stage")
}

fn clear<T: DeviceCopy>(stream: &CudaStream, buffer: &DeviceBuffer<T>) -> Result<()> {
    stream.context().bind_to_thread()?;
    // SAFETY: the target has the stated byte size and belongs to this stream.
    unsafe {
        memset_d8_async(
            buffer.cu_deviceptr(),
            0,
            buffer.num_bytes(),
            stream.cu_stream(),
        )?
    };
    Ok(())
}
