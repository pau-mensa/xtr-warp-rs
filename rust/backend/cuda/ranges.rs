//! Prepare compact posting descriptors directly from CUDA selection output.

use super::{
    query::QueryInput,
    selector::{AdaptiveSelectionArgs, DeviceSelection, SelectionScratch},
    CudaCentroidIndex, CudaPostingSizes, CudaRuntime, DenseKernel, SelectionOptions,
};
use anyhow::{ensure, Context, Result};
use cuda_core::{launch_kernel_on_stream, DeviceBuffer, Stream};
use std::ffi::c_void;
use std::sync::Arc;

const LANES: u32 = 128;

/// Flat token-major ranges. The row prefix repeats its initial zero per
/// query, and each tile prefix holds one end per cell.
#[derive(Debug, PartialEq)]
pub struct PreparedPostingRanges {
    pub begins: Vec<i64>,
    pub counts: Vec<i64>,
    pub row_offsets: Vec<i64>,
    pub tile_ends: Vec<i64>,
    pub totals: Vec<i64>,
}

pub(super) struct RangeShape {
    pub(super) queries: u32,
    pub(super) cells_per_query: u32,
    cells: usize,
    offsets: usize,
}

impl RangeShape {
    pub(super) fn for_queries(
        query_values: usize,
        dim: usize,
        tokens_per_query: usize,
        nprobe: usize,
    ) -> Result<Self> {
        let width = tokens_per_query
            .checked_mul(dim)
            .context("Query shape overflow")?;
        ensure!(
            width > 0 && query_values % width == 0,
            "Invalid padded query batch shape"
        );
        Self::new(query_values / width, tokens_per_query, nprobe)
    }

    fn new(queries: usize, tokens_per_query: usize, nprobe: usize) -> Result<Self> {
        let per_query = tokens_per_query
            .checked_mul(nprobe)
            .context("Posting cell count overflow")?;
        Self::with_cells(queries, per_query)
    }

    pub(super) fn with_cells(queries: usize, cells_per_query: usize) -> Result<Self> {
        let cells = queries
            .checked_mul(cells_per_query)
            .context("Posting batch size overflow")?;
        Ok(Self {
            queries: u32::try_from(queries)?,
            cells_per_query: u32::try_from(cells_per_query)?,
            cells,
            offsets: cells
                .checked_add(queries)
                .context("Posting offsets size overflow")?,
        })
    }

    fn empty(&self) -> PreparedPostingRanges {
        PreparedPostingRanges {
            begins: vec![0; self.cells],
            counts: vec![0; self.cells],
            row_offsets: vec![0; self.offsets],
            tile_ends: vec![0; self.cells],
            totals: vec![0; self.queries as usize],
        }
    }
}

pub(super) struct DevicePostingRanges {
    pub(super) begins: DeviceBuffer<i64>,
    pub(super) counts: DeviceBuffer<i64>,
    pub(super) row_offsets: DeviceBuffer<i64>,
    pub(super) tile_ends: DeviceBuffer<i64>,
    pub(super) totals: DeviceBuffer<i64>,
}

impl DevicePostingRanges {
    fn new(stream: &Arc<Stream>, shape: &RangeShape) -> Result<Self> {
        // SAFETY: the prepare kernel fills every element on this stream,
        // including the initial offset and total for every empty query.
        unsafe {
            Ok(Self {
                begins: DeviceBuffer::uninitialized_async(stream, shape.cells)?,
                counts: DeviceBuffer::uninitialized_async(stream, shape.cells)?,
                row_offsets: DeviceBuffer::uninitialized_async(stream, shape.offsets)?,
                tile_ends: DeviceBuffer::uninitialized_async(stream, shape.cells)?,
                totals: DeviceBuffer::uninitialized_async(stream, shape.queries as usize)?,
            })
        }
    }

    fn read(&self, stream: &Stream) -> Result<PreparedPostingRanges> {
        Ok(PreparedPostingRanges {
            begins: self.begins.to_host_vec(stream)?,
            counts: self.counts.to_host_vec(stream)?,
            row_offsets: self.row_offsets.to_host_vec(stream)?,
            tile_ends: self.tile_ends.to_host_vec(stream)?,
            totals: self.totals.to_host_vec(stream)?,
        })
    }

    fn retain_after_stream_failure(&self) {
        for storage in [
            self.begins.storage(),
            self.counts.storage(),
            self.row_offsets.storage(),
            self.tile_ends.storage(),
            self.totals.storage(),
        ] {
            std::mem::forget(storage.clone());
        }
    }
}

pub(super) struct SearchRangeScratch {
    pub(super) selection: SelectionScratch,
    ranges: DevicePostingRanges,
    pub(super) query_upload: DeviceBuffer<f32>,
}

impl SearchRangeScratch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runtime: &CudaRuntime,
        dim: usize,
        centroids: usize,
        tokens: usize,
        batch: usize,
        selection: SelectionOptions,
        max_token_nprobe: usize,
        cells_per_query: usize,
    ) -> Result<Self> {
        let stream = &runtime.compute_stream;
        let rows = tokens
            .checked_mul(batch)
            .context("CUDA query batch size overflow")?;
        let values = rows.checked_mul(dim).context("CUDA query size overflow")?;
        let shape = RangeShape::with_cells(batch, cells_per_query)?;
        Ok(Self {
            selection: SelectionScratch::new(
                stream,
                rows,
                centroids,
                selection,
                max_token_nprobe,
                shape.cells,
            )?,
            ranges: DevicePostingRanges::new(stream, &shape)?,
            query_upload: DeviceBuffer::zeroed(stream, values)?,
        })
    }
}

impl CudaRuntime {
    /// Diagnostic entry point for the device handoff from selection to
    /// scoring. Dense scores and selected IDs are never read by the host.
    pub fn prepare_posting_ranges(
        &mut self,
        centroids: &CudaCentroidIndex,
        sizes: &CudaPostingSizes,
        queries: &[f32],
        tokens_per_query: usize,
        variant: DenseKernel,
        options: SelectionOptions,
    ) -> Result<PreparedPostingRanges> {
        let shape = RangeShape::for_queries(
            queries.len(),
            centroids.dim,
            tokens_per_query,
            options.nprobe,
        )?;
        self.with_posting_ranges(
            centroids,
            sizes,
            sizes,
            QueryInput::Host(queries),
            0..queries.len(),
            tokens_per_query,
            variant,
            options,
            None,
            &shape,
            None,
            |runtime, _, _, ranges| ranges.read(&runtime.compute_stream),
        )
        .map(|ranges| ranges.unwrap_or_else(|| shape.empty()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_posting_ranges<T>(
        &self,
        centroids: &CudaCentroidIndex,
        sizes: &CudaPostingSizes,
        local_sizes: &CudaPostingSizes,
        queries: QueryInput<'_>,
        query_range: std::ops::Range<usize>,
        tokens_per_query: usize,
        variant: DenseKernel,
        options: SelectionOptions,
        adaptive: Option<AdaptiveSelectionArgs>,
        shape: &RangeShape,
        scratch: Option<&SearchRangeScratch>,
        consume: impl FnOnce(
            &Self,
            &DeviceBuffer<f32>,
            &DeviceSelection,
            &DevicePostingRanges,
        ) -> Result<T>,
    ) -> Result<Option<T>> {
        ensure!(
            shape.queries <= self.context.launch_limits()?.max_grid_dim().0,
            "Query count exceeds CUDA grid limits"
        );
        // Each token selects distinct centroid lists, so this bounds every
        // inclusive row and tile sum in the scan, including partial blocks.
        local_sizes
            .total
            .checked_mul(i64::try_from(tokens_per_query)?)
            .context("Posting range count exceeds i64")?;
        let queries = queries.on_device(self, query_range, scratch.map(|s| &s.query_upload))?;
        self.with_device_selection(
            centroids,
            sizes,
            &queries,
            variant,
            options,
            adaptive,
            scratch.map(|s| &s.selection),
            |runtime, queries, selected| {
                let stream = &runtime.compute_stream;
                let owned;
                let ranges = match scratch {
                    Some(scratch) => &scratch.ranges,
                    None => {
                        owned = DevicePostingRanges::new(stream, shape)?;
                        &owned
                    },
                };
                let result = runtime
                    .enqueue_posting_ranges(shape, selected, local_sizes, ranges)
                    .and_then(|_| consume(runtime, queries, selected, ranges));
                if result.is_err() && stream.synchronize().is_err() {
                    ranges.retain_after_stream_failure();
                    std::mem::forget((
                        local_sizes.offsets.storage().clone(),
                        runtime.prepare_ranges.clone(),
                        stream.clone(),
                    ));
                }
                result
            },
        )
    }

    fn enqueue_posting_ranges(
        &self,
        shape: &RangeShape,
        selected: &DeviceSelection,
        sizes: &CudaPostingSizes,
        output: &DevicePostingRanges,
    ) -> Result<()> {
        ensure!(
            selected.ids.len() == shape.cells
                && output.begins.len() >= shape.cells
                && output.totals.len() >= shape.queries as usize,
            "Selected posting cell count mismatch"
        );
        let mut pointers = [
            selected.ids.cu_deviceptr(),
            selected.valid.cu_deviceptr(),
            sizes.offsets.cu_deviceptr(),
            output.begins.cu_deviceptr(),
            output.counts.cu_deviceptr(),
            output.row_offsets.cu_deviceptr(),
            output.tile_ends.cu_deviceptr(),
            output.totals.cu_deviceptr(),
        ];
        let mut cells = shape.cells_per_query;
        let mut args: Vec<*mut c_void> = pointers
            .iter_mut()
            .map(|ptr| std::ptr::from_mut(ptr).cast())
            .collect();
        args.push(std::ptr::from_mut(&mut cells).cast());
        // SAFETY: selected IDs and masks were written by the preceding
        // same-stream selector against this size table. Every block owns
        // its query's complete, disjoint slices of the output buffers.
        unsafe {
            launch_kernel_on_stream(
                &self.prepare_ranges,
                (shape.queries, 1, 1),
                (LANES, 1, 1),
                0,
                &self.compute_stream,
                &mut args,
            )
        }
        .context("Preparing selected CUDA posting ranges")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn device_ranges_match_reference_across_scan_blocks() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        let dim = 8;
        let nprobe = 4;
        let tokens = 129;
        let sizes = [0i64, (1 << 33) + 1, 255, 256, 257, 513];
        let mut centroids = vec![0.0; sizes.len() * dim];
        for i in 0..sizes.len() {
            centroids[i * dim] = (i + 1) as f32;
            centroids[i * dim + 1] = (sizes.len() - i) as f32;
        }
        let mut queries = vec![0.0; 3 * tokens * dim];
        for (i, row) in queries.chunks_exact_mut(dim).enumerate() {
            if i / tokens != 1 && i % 3 != 0 {
                row[i / tokens / 2] = 1.0;
            }
        }
        let options = SelectionOptions {
            bound: sizes.len(),
            nprobe,
            t_prime: 5,
            threshold: 0.4,
        };
        let index = runtime.upload_centroids(&centroids, dim)?;
        let device_sizes = runtime.upload_posting_sizes(&sizes)?;
        let expected = reference(
            &runtime.select_centroids(
                &index,
                &device_sizes,
                &queries,
                DenseKernel::Tile32x64,
                options,
            )?,
            &sizes,
            tokens,
            nprobe,
        );
        assert_eq!(
            runtime.prepare_posting_ranges(
                &index,
                &device_sizes,
                &queries,
                tokens,
                DenseKernel::Tile32x64,
                options
            )?,
            expected,
        );
        let no_probes = SelectionOptions {
            nprobe: 0,
            ..options
        };
        assert_eq!(
            runtime.prepare_posting_ranges(
                &index,
                &device_sizes,
                &queries,
                tokens,
                DenseKernel::Tile32x64,
                no_probes
            )?,
            RangeShape::new(3, tokens, 0)?.empty(),
        );
        Ok(())
    }

    fn reference(
        selected: &super::super::CentroidSelection,
        sizes: &[i64],
        tokens: usize,
        probes: usize,
    ) -> PreparedPostingRanges {
        let mut offsets = vec![0];
        for &size in sizes {
            offsets.push(offsets.last().unwrap() + size);
        }
        let cells = tokens * probes;
        let shape = RangeShape::new(selected.ids.len() / cells, tokens, probes).unwrap();
        let mut result = shape.empty();
        for (query, (ids, valid)) in selected
            .ids
            .chunks_exact(cells)
            .zip(selected.valid.chunks_exact(cells))
            .enumerate()
        {
            let mut rows = 0;
            let mut tiles = 0;
            for (i, (&id, &valid)) in ids.iter().zip(valid).enumerate() {
                let pos = query * cells + i;
                if valid != 0 {
                    let id = id as usize;
                    result.begins[pos] = offsets[id];
                    result.counts[pos] = sizes[id];
                    rows += sizes[id];
                    tiles += (sizes[id] + 255) / 256;
                }
                result.row_offsets[query * (cells + 1) + i + 1] = rows;
                result.tile_ends[pos] = tiles;
            }
            result.totals[query] = rows;
        }
        result
    }
}
