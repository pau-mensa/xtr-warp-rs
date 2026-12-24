//! CPU Lloyd clustering with bounded distance tiles.

use super::dense::{CentroidLayout, CentroidTable, QUERY_TILE};
use anyhow::{ensure, Context, Result};
use half::f16;
use rand::{seq::index, Rng};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};

pub(crate) struct LloydOptions {
    pub count: usize,
    pub iterations: usize,
    pub data_tile: usize,
    pub centroid_tile: usize,
    pub threads: usize,
    #[cfg(feature = "cuda")]
    pub cuda_ordinal: Option<usize>,
}

pub(crate) fn cluster(
    data: &mut [f32],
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
        options.iterations > 0
            && options.data_tile > 0
            && options.centroid_tile > 0
            && options.threads > 0,
        "K-means iterations, tile sizes and thread count must be positive"
    );
    ensure!(
        data.iter().all(|value| value.is_finite()),
        "K-means requires finite embeddings"
    );

    for row in data.chunks_exact_mut(dim) {
        normalize(row);
    }
    let norms: Vec<_> = data.chunks_exact(dim).map(squared_norm).collect();
    let mut centroids = Vec::with_capacity(count * dim);
    for row in index::sample(rng, rows, count).iter() {
        centroids.extend_from_slice(&data[row * dim..(row + 1) * dim]);
    }

    #[cfg(feature = "cuda")]
    let mut cuda = options
        .cuda_ordinal
        .map(crate::backend::cuda::kmeans::CudaLloyd::new)
        .transpose()?;
    #[cfg(feature = "cuda")]
    let use_half = cuda.is_some();
    #[cfg(not(feature = "cuda"))]
    let use_half = false;
    let workers = (!use_half)
        .then(|| {
            ThreadPoolBuilder::new()
                .num_threads(options.threads)
                .build()
        })
        .transpose()?;
    if use_half {
        for center in &mut centroids {
            *center = f16::from_f32(*center).to_f32();
        }
    }
    let mut distances = vec![0.0; rows];
    let mut ids = vec![0; rows];
    let mut sums = vec![0.0; centroids.len()];
    let mut counts = vec![0usize; count];
    for _ in 0..options.iterations {
        distances.fill(f32::INFINITY);
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut cuda {
            cuda.assign(
                data,
                &norms,
                &centroids,
                dim,
                options.data_tile,
                options.centroid_tile,
                &mut distances,
                &mut ids,
            )?;
        }
        if let Some(workers) = &workers {
            for (tile, centers) in centroids
                .chunks(options.centroid_tile.min(count) * dim)
                .enumerate()
            {
                let start_id = tile * options.centroid_tile.min(count);
                let center_norms: Vec<_> = centers.chunks_exact(dim).map(squared_norm).collect();
                let table = CentroidTable::new(centers.to_vec(), dim, CentroidLayout::Panels)?;
                for start in (0..rows).step_by(options.data_tile) {
                    let end = start.saturating_add(options.data_tile).min(rows);
                    update_assignments(
                        workers,
                        &table,
                        start_id,
                        &center_norms,
                        &data[start * dim..end * dim],
                        &norms[start..end],
                        &mut distances[start..end],
                        &mut ids[start..end],
                        dim,
                    )?;
                }
            }
        }

        sums.fill(0.0);
        counts.fill(0);
        for (row, &id) in data.chunks_exact(dim).zip(&ids) {
            counts[id] += 1;
            for (sum, &value) in sums[id * dim..(id + 1) * dim].iter_mut().zip(row) {
                *sum += if use_half {
                    f16::from_f32(value).to_f32()
                } else {
                    value
                };
            }
        }

        let mut shift = 0.0;
        for (id, (centroid, sum)) in centroids
            .chunks_exact_mut(dim)
            .zip(sums.chunks_exact_mut(dim))
            .enumerate()
        {
            if counts[id] == 0 {
                let row = rng.random_range(0..rows);
                sum.copy_from_slice(&data[row * dim..(row + 1) * dim]);
            } else {
                for value in sum.iter_mut() {
                    *value /= counts[id] as f32;
                }
            }
            if use_half {
                for value in sum.iter_mut() {
                    *value = f16::from_f32(*value).to_f32();
                }
            }
            shift += centroid
                .iter()
                .zip(sum.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            centroid.copy_from_slice(sum);
        }
        if shift < 1e-8 {
            break;
        }
    }

    for centroid in centroids.chunks_exact_mut(dim) {
        normalize(centroid);
    }
    Ok(centroids)
}

#[allow(clippy::too_many_arguments)]
fn update_assignments(
    workers: &ThreadPool,
    table: &CentroidTable,
    start_id: usize,
    center_norms: &[f32],
    data: &[f32],
    norms: &[f32],
    best: &mut [f32],
    ids: &mut [usize],
    dim: usize,
) -> Result<()> {
    let rows_per_worker = norms.len().div_ceil(workers.current_num_threads());
    let elements = rows_per_worker * dim;
    let tile_elements = QUERY_TILE
        .checked_mul(dim)
        .context("K-means tile size overflow")?;
    workers.install(|| {
        data.par_chunks(elements)
            .zip(norms.par_chunks(rows_per_worker))
            .zip(best.par_chunks_mut(rows_per_worker))
            .zip(ids.par_chunks_mut(rows_per_worker))
            .for_each(|(((data, norms), best), ids)| {
                let mut scores = Vec::new();
                for (tile, query) in data.chunks(tile_elements).enumerate() {
                    table.score_tile(query, &mut scores);
                    for (row, dots) in scores.chunks_exact(table.stride()).enumerate() {
                        let query = tile * QUERY_TILE + row;
                        for (id, (&dot, &center_norm)) in dots.iter().zip(center_norms).enumerate()
                        {
                            let distance = (-2.0f32).mul_add(dot, norms[query] + center_norm);
                            if distance < best[query] {
                                best[query] = distance;
                                ids[query] = start_id + id;
                            }
                        }
                    }
                }
            })
    });
    Ok(())
}

fn squared_norm(row: &[f32]) -> f32 {
    row.iter().map(|value| value * value).sum()
}

fn normalize(row: &mut [f32]) {
    let scale = squared_norm(row).sqrt().max(1e-12);
    for value in row {
        *value /= scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn trains_unit_centroids_with_partial_tiles_and_empty_clusters() -> Result<()> {
        let data = [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 3.0];
        let mut results = Vec::new();
        for (data_tile, centroid_tile, threads) in [(1, 1, 1), (32, 32, 3)] {
            let options = LloydOptions {
                count: 3,
                iterations: 7,
                data_tile,
                centroid_tile,
                threads,
                #[cfg(feature = "cuda")]
                cuda_ordinal: None,
            };
            let output = cluster(
                &mut data.clone(),
                2,
                &options,
                &mut StdRng::seed_from_u64(3),
            )?;
            assert!(output.chunks_exact(2).any(|row| row == [1.0, 0.0]));
            assert!(output.chunks_exact(2).any(|row| row == [0.0, 1.0]));
            assert!(output.chunks_exact(2).all(|row| squared_norm(row) == 1.0));
            results.push(output);
        }
        assert_eq!(results[0], results[1]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn cuda_clustering_matches_known_centers_with_partial_tiles() -> Result<()> {
        let data = [1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 3.0];
        let mut outputs = Vec::new();
        for cuda_ordinal in [None, Some(0)] {
            let options = LloydOptions {
                count: 3,
                iterations: 7,
                data_tile: 3,
                centroid_tile: 2,
                threads: 2,
                cuda_ordinal,
            };
            outputs.push(cluster(
                &mut data.clone(),
                2,
                &options,
                &mut StdRng::seed_from_u64(3),
            )?);
        }
        assert_eq!(outputs[0], outputs[1]);
        Ok(())
    }
}
