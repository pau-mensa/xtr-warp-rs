//! Dot products against the original contiguous FP32 centroid rows.

pub(super) fn dot_products(query: &[f32], centroids: &[f32], scores: &mut Vec<f32>) {
    scores.clear();
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime feature detection above, rows match query width.
        unsafe { x86::dot_products(query, centroids, scores) };
        return;
    }
    scores.extend(
        centroids
            .chunks_exact(query.len())
            .map(|row| scalar(query, row)),
    );
}

fn scalar(query: &[f32], row: &[f32]) -> f32 {
    query.iter().zip(row).map(|(&q, &c)| q * c).sum()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_products(query: &[f32], centroids: &[f32], scores: &mut Vec<f32>) {
        let dim = query.len();
        let vector_end = dim / 8 * 8;
        scores.extend(centroids.chunks_exact(dim).map(|row| {
            let mut accumulator = _mm256_setzero_ps();
            for offset in (0..vector_end).step_by(8) {
                let q = _mm256_loadu_ps(query.as_ptr().add(offset));
                let c = _mm256_loadu_ps(row.as_ptr().add(offset));
                accumulator = _mm256_fmadd_ps(q, c, accumulator);
            }
            let mut lanes = [0.0; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), accumulator);
            lanes.into_iter().sum::<f32>() + super::scalar(&query[vector_end..], &row[vector_end..])
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_centroid_scores_match_scalar_for_partial_vectors() {
        for dim in [4, 12, 96, 128, 132] {
            let q: Vec<_> = (0..dim).map(|d| (d as f32 * 0.3).sin()).collect();
            let c: Vec<_> = (0..dim * 65).map(|d| (d as f32 * 0.1).cos()).collect();
            let mut scores = Vec::new();
            dot_products(&q, &c, &mut scores);
            assert_eq!(scores.len(), 65);
            for (row, score) in c.chunks_exact(dim).zip(scores) {
                assert!((scalar(&q, row) - score).abs() < 2e-5);
            }
        }
    }
}
