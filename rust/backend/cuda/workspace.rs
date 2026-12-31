//! Size CUDA retrieval scratch against the free memory of each device.

use super::{
    refine::RefineWorkspace,
    selector::{selection_scratch_bytes, ScoreRanker},
    CudaIndex, CudaRuntime, CudaSearchOptions, SelectionOptions,
};
use crate::storage::posting_map::effective_refine_depth;
use anyhow::{bail, Context, Result};
use cuda_core::{sys, DriverError};

const DENSE_TILE_BYTES: usize = 128 * 1024 * 1024;
const MAXIMA_TILE_BYTES: usize = 128 * 1024 * 1024;
const MAX_HEADROOM: usize = 32 * 1024 * 1024;
pub(super) const UPLOAD_CHUNK: usize = 16_384;

#[derive(Clone, Copy, Debug)]
pub(super) struct SearchPlan {
    pub(super) batch: usize,
    pub(super) tokens: usize,
    pub(super) documents: u32,
    pub(super) batch_selection: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ProbeBudget {
    pub(super) cells_per_query: Option<usize>,
    pub(super) max_token_nprobe: usize,
}

impl ProbeBudget {
    pub(super) fn uniform(nprobe: usize) -> Self {
        Self {
            cells_per_query: None,
            max_token_nprobe: nprobe,
        }
    }

    pub(super) fn cells_for(self, tokens: usize, nprobe: usize) -> usize {
        match self.cells_per_query {
            Some(total) => total.min(tokens.saturating_mul(self.max_token_nprobe)),
            None => tokens.saturating_mul(nprobe),
        }
    }
}

pub(super) struct WorkspaceBudget<'a> {
    devices: Vec<(&'a CudaRuntime, usize)>,
    selection: SelectionOptions,
    probe_budget: ProbeBudget,
    dim: usize,
    lut_per_token: usize,
    cap_per_token: usize,
    documents: u32,
    k: usize,
    refine_depth: usize,
    candidates: u32,
    deleted: usize,
    filter_ids: Option<usize>,
    hybrid: bool,
    centroids: usize,
}

impl<'a> WorkspaceBudget<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        primary: &'a CudaIndex,
        secondary: &'a [CudaIndex],
        search: &CudaSearchOptions,
        selection: SelectionOptions,
        probe_budget: ProbeBudget,
        subsets: Option<&[Vec<i64>]>,
        hybrid: bool,
    ) -> Result<Self> {
        let devices = std::iter::once(primary)
            .chain(secondary)
            .map(|index| {
                let available = available_bytes_cached(&index.runtime)?;
                Ok((
                    &index.runtime,
                    available.min(search.cuda_workspace_bytes.unwrap_or(usize::MAX)),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let documents = primary.documents.count;
        let deleted = primary.deleted.len();
        let (k, candidates) = rank_limits(search, documents, deleted);
        let refine_depth =
            effective_refine_depth(search.refine_candidates, k).min(documents as usize);
        let centroids = primary.metadata.num_centroids;
        let dim = primary.metadata.dim;
        let cap_per_token = if primary.metadata.cap_codec.is_some() {
            (dim + 1) * size_of::<f32>()
        } else {
            0
        };
        Ok(Self {
            devices,
            selection,
            probe_budget,
            dim,
            lut_per_token: primary.lut_floats_per_token() * size_of::<f32>(),
            cap_per_token,
            documents,
            k,
            refine_depth,
            candidates,
            deleted,
            filter_ids: subsets.map(|sets| sets.iter().map(Vec::len).max().unwrap_or(0)),
            hybrid,
            centroids,
        })
    }

    pub(super) fn run<T>(
        mut self,
        batch: usize,
        tokens: usize,
        execute: impl Fn(SearchPlan) -> Result<T>,
    ) -> Result<T> {
        let plan = self.plan(batch, tokens)?;
        match execute(plan) {
            Err(error)
                if error
                    .downcast_ref::<DriverError>()
                    .is_some_and(|e| e.0 == sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY) =>
            {
                // Other GPU users can change availability between sizing and
                // allocation. Retry from an empty result with smaller scratch.
                for (runtime, _) in &self.devices {
                    runtime.compute_stream.synchronize()?;
                }
                let (primary, secondary) = self.bytes(plan, tokens)?;
                let minimum = SearchPlan {
                    batch: 1,
                    tokens: 1,
                    documents: 1,
                    batch_selection: false,
                };
                let (min_primary, min_secondary) = self.bytes(minimum, tokens)?;
                for (index, (runtime, limit)) in self.devices.iter_mut().enumerate() {
                    let (attempted, floor) = if index == 0 {
                        (primary, min_primary)
                    } else {
                        (secondary, min_secondary)
                    };
                    *limit = (*limit)
                        .min(available_bytes(runtime)?)
                        .min((attempted / 2).max(floor));
                }
                let retry = self.plan(batch, tokens)?;
                execute(retry).context("CUDA search could not allocate its reduced workspace")
            },
            result => result,
        }
    }

    pub(super) fn plan(&self, batch: usize, tokens: usize) -> Result<SearchPlan> {
        let docs = self.documents;
        let max_tile = self.max_tile(tokens, docs);
        let mut plan = SearchPlan {
            batch: 1,
            tokens: 1,
            documents: docs,
            batch_selection: false,
        };
        if self.devices.len() == 1 && !self.hybrid {
            let dense = tokens
                .saturating_mul(self.centroids)
                .saturating_mul(4)
                .max(1);
            let max_batch = batch.min((DENSE_TILE_BYTES / dense).max(1));
            let fast = SearchPlan {
                batch_selection: true,
                ..plan
            };
            if self.fits(fast, tokens)? {
                plan = fast;
                plan.batch = largest(max_batch, |batch| {
                    self.fits(SearchPlan { batch, ..plan }, tokens)
                })?;
                plan.tokens = largest(max_tile, |tile| {
                    self.fits(
                        SearchPlan {
                            tokens: tile,
                            ..plan
                        },
                        tokens,
                    )
                })?;
                return Ok(plan);
            }
        }
        let dense_per_token = self.centroids.saturating_mul(4).max(1);
        let max_selection_tile = (DENSE_TILE_BYTES / dense_per_token).max(1);
        if self.fits(plan, tokens)? {
            plan.batch = largest(batch, |batch| {
                self.fits(SearchPlan { batch, ..plan }, tokens)
            })?;
            let max_tile = max_tile.min(max_selection_tile);
            plan.tokens = largest(max_tile, |tile| {
                self.fits(
                    SearchPlan {
                        tokens: tile,
                        ..plan
                    },
                    tokens,
                )
            })?;
            return Ok(plan);
        }

        plan.documents = 1;
        self.check_minimum(plan, tokens)?;
        let max_documents = largest(docs as usize - 1, |documents| {
            self.fits(
                SearchPlan {
                    documents: documents as u32,
                    ..plan
                },
                tokens,
            )
        })? as u32;
        // Balance the ranges without adding a scan, then use any spare
        // capacity for more tokens per tile.
        plan.documents = docs.div_ceil(docs.div_ceil(max_documents));
        let max_tile = self
            .max_tile(tokens, plan.documents)
            .min(max_selection_tile);
        plan.tokens = largest(max_tile, |tile| {
            self.fits(
                SearchPlan {
                    tokens: tile,
                    ..plan
                },
                tokens,
            )
        })?;
        Ok(plan)
    }

    fn max_tile(&self, tokens: usize, documents: u32) -> usize {
        tokens.min((MAXIMA_TILE_BYTES / (documents as usize * size_of::<u32>())).max(1))
    }

    fn bytes(&self, plan: SearchPlan, query_tokens: usize) -> Result<(usize, usize)> {
        let docs = plan.documents as usize;
        let (query_rows, selection_batch, lut_tokens, cell_tokens) = if plan.batch_selection {
            (
                query_tokens.saturating_mul(plan.batch),
                plan.batch,
                query_tokens.saturating_mul(plan.batch),
                query_tokens,
            )
        } else {
            (plan.tokens, 1, plan.tokens, plan.tokens)
        };
        let cells_per_query = self
            .probe_budget
            .cells_for(cell_tokens, self.selection.nprobe);
        let total_cells = selection_batch.saturating_mul(cells_per_query);
        let selection_bytes = selection_scratch_bytes(
            u32::try_from(self.centroids)?,
            self.selection,
            self.probe_budget.max_token_nprobe,
            query_rows,
            total_cells,
        )?
        .saturating_add(total_cells.saturating_mul(32))
        .saturating_add(query_rows.saturating_mul(self.dim * size_of::<f32>()));
        let maxima = docs.saturating_mul(plan.tokens).saturating_mul(4);
        let token_scratch = [
            maxima,
            lut_tokens.saturating_mul(self.lut_per_token),
            lut_tokens.saturating_mul(self.cap_per_token),
            selection_bytes,
            selection_batch.saturating_mul(16),
            self.filter_ids
                .map_or(0, |ids| docs + ids.min(docs).min(UPLOAD_CHUNK) * 8),
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add);

        let [first, second] =
            ScoreRanker::capacity(plan.documents, self.candidates.min(plan.documents))?;
        let partials_bytes = if plan.batch_selection
            && plan.documents == self.documents
            && plan.tokens >= query_tokens
        {
            super::search::doc_partials_capacity(plan.documents, self.candidates)
                .saturating_mul(size_of::<i64>())
        } else {
            0
        };
        let refine_bytes = if self.refine_depth > 0 {
            let (maxima_tokens, refine_batch) = if plan.batch_selection {
                (query_tokens, plan.batch)
            } else {
                (plan.tokens, 1)
            };
            RefineWorkspace::required_bytes(
                self.refine_depth,
                self.k,
                maxima_tokens,
                refine_batch,
                !plan.batch_selection,
            )?
        } else {
            0
        };
        let primary = [
            token_scratch,
            (docs + 1) * 4,
            (first + second) * 8,
            partials_bytes,
            self.deleted.saturating_mul(8),
            self.k.saturating_mul(plan.batch).saturating_mul(16),
            refine_bytes,
            if self.devices.len() > 1 { maxima } else { 0 },
            if plan.documents < self.documents {
                self.candidates as usize * 16
            } else {
                0
            },
            if self.hybrid {
                docs.min(UPLOAD_CHUNK) * 16
            } else {
                0
            },
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add);
        Ok((primary, token_scratch))
    }

    fn fits(&self, plan: SearchPlan, query_tokens: usize) -> Result<bool> {
        let (primary, secondary) = self.bytes(plan, query_tokens)?;
        Ok(primary <= self.devices[0].1
            && self.devices[1..]
                .iter()
                .all(|&(_, budget)| secondary <= budget))
    }

    fn check_minimum(&self, plan: SearchPlan, query_tokens: usize) -> Result<()> {
        let (primary, secondary) = self.bytes(plan, query_tokens)?;
        for (i, &(runtime, budget)) in self.devices.iter().enumerate() {
            let required = if i == 0 { primary } else { secondary };
            if required > budget {
                let device = runtime.ordinal();
                bail!(
                    "CUDA search workspace on cuda:{device} needs at least {required} bytes for one query token and one document slot, but the available budget is {budget} bytes"
                );
            }
        }
        Ok(())
    }
}

pub(super) fn rank_limits(
    options: &CudaSearchOptions,
    documents: u32,
    deleted: usize,
) -> (usize, u32) {
    let docs = documents as usize;
    let k = options.k.min(docs);
    let refine_depth = effective_refine_depth(options.refine_candidates, k).min(docs);
    let target = k.max(refine_depth);
    let candidates = target
        .max(options.max_candidates)
        .min(target.saturating_add(deleted))
        .min(docs) as u32;
    (k, candidates)
}

fn available_bytes_cached(runtime: &CudaRuntime) -> Result<usize> {
    let free = runtime
        .cached_free_bytes()
        .with_context(|| format!("Querying free VRAM on CUDA device {}", runtime.ordinal()))?;
    Ok(free - (free / 16).min(MAX_HEADROOM))
}

fn available_bytes(runtime: &CudaRuntime) -> Result<usize> {
    let free = runtime
        .free_bytes()
        .with_context(|| format!("Querying free VRAM on CUDA device {}", runtime.ordinal()))?;
    Ok(free - (free / 16).min(MAX_HEADROOM))
}

// The caller establishes that one fits. Scratch is monotone in each size
// within a search mode and partitioned plans include their merge buffers.
fn largest(max: usize, fits: impl Fn(usize) -> Result<bool>) -> Result<usize> {
    let mut low = 1;
    let mut high = max;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if fits(middle)? {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}
