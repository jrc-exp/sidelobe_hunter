//! Rank shortlisted beam extensions using the coupled parity of short
//! and long lags. Only the geometry is exact. Future incident products
//! are approximated by independent draws within a lag, with replacement.
//!
//! For each k <= N/2, j counts future edits within k sites of either end.
//! The pair of lags k and N-k sees 2h-j and j product incidences. If both
//! ends of a product are edited, the two incidences cancel. The parity of
//! the number of changes is exact even then. The DP sums over one shared
//! path j(k) rather than multiplying the independent marginals for j.

use super::*;

const STRIDE: usize = 48;
pub(super) struct Geometry {
    // Short lags stored in decreasing incident count, long in increasing.
    odds: Vec<[f64; STRIDE]>,
}

impl Geometry {
    pub(super) fn new<const N: usize>(t: i32, parity: usize) -> Self {
        let mut odds = vec![[1.; STRIDE]; N / 64 * 128];
        for b in 0..N / 64 {
            let m = (N - 64 * b - 32) as f64;
            let mut p: [f64; 128] = std::array::from_fn(|c| chance::terminal(c as i32 - t, parity));
            for r in 0..=30 {
                for c in 0..128 {
                    odds[128 * b + c][if b < N / 128 { 31 - r } else { r }] = p[c].max(1e-5);
                }
                p = std::array::from_fn(|c| {
                    let positive = (0.5 + 0.5 * c as f64 / m).min(1.);
                    positive * p[c.abs_diff(2)] + (1. - positive) * p[(c + 2).min(127)]
                });
            }
        }
        Self { odds }
    }

    // Entry j of f accumulates all ways to choose j edits from the
    // endpoint pairs already visited. At a pair with a sites free the
    // transition is multiplication by (1+z)^a. At N/2 there is only one
    // lag and every remaining choice has j=h, so the final row is scalar.
    unsafe fn weight<const N: usize, const BLOCKS: usize>(
        &self,
        c: &Seq,
        available: &[u8],
        h: usize,
    ) -> f64 {
        assert!(h > 0 && h < 8 * BLOCKS && BLOCKS <= 2 && available.len() == N / 2);
        let zero = _mm512_setzero_pd();
        let mut f = [zero; BLOCKS];
        f[0] = _mm512_mask_mov_pd(zero, 1, _mm512_set1_pd(1.));
        for k in 1..=N / 2 {
            let a = available[k - 1];
            let mut prev = zero;
            let left = &self.odds[((k - 1) >> 6) * 128 + c[k - 1].unsigned_abs() as usize];
            let right = &self.odds[((N - k - 1) >> 6) * 128 + c[N - k - 1].unsigned_abs() as usize];
            for b in 0..BLOCKS {
                let v = f[b];
                let one = _mm512_castsi512_pd(_mm512_alignr_epi64::<7>(
                    _mm512_castpd_si512(v),
                    _mm512_castpd_si512(prev),
                ));
                let two = _mm512_castsi512_pd(_mm512_alignr_epi64::<6>(
                    _mm512_castpd_si512(v),
                    _mm512_castpd_si512(prev),
                ));
                let y = match a {
                    2 => _mm512_add_pd(_mm512_add_pd(v, two), _mm512_add_pd(one, one)),
                    1 => _mm512_add_pd(v, one),
                    _ => v,
                };
                prev = v;
                let l = _mm512_loadu_pd(left.as_ptr().add(31 - 2 * h + 8 * b));
                let r = if k < N / 2 {
                    _mm512_loadu_pd(right.as_ptr().add(8 * b))
                } else {
                    _mm512_set1_pd(1.)
                };
                f[b] = _mm512_mul_pd(y, _mm512_mul_pd(l, r));
            }
        }
        let block: [f64; 8] = std::mem::transmute(f[h / 8]);
        block[h % 8]
    }

    pub(super) fn price<const N: usize>(
        &self,
        c: &Seq,
        available: &[u8],
        h: usize,
        depth: usize,
    ) -> i32 {
        let score = unsafe {
            if h < 8 {
                self.weight::<N, 1>(c, available, h)
            } else {
                self.weight::<N, 2>(c, available, h)
            }
        };
        // Divide by C(N-depth,h). The constant is common to all children
        // at the level, but retaining it makes the scale interpretable.
        let mut ways = 1.;
        for i in 0..h {
            ways *= (N - depth - i) as f64 / (i + 1) as f64;
        }
        ((ways.ln() - score.max(1e-290).ln()) * 2048.).round() as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_survives_shared_edges() {
        // Exhaust all edit sets, including adjacent pairs and both ends.
        let n = 12;
        let x: Vec<i8> = (0..n)
            .map(|i| if mix(i as u64) & 1 == 0 { 1 } else { -1 })
            .collect();
        let c = direct(&x);
        for mask in 0usize..1 << n {
            let h = mask.count_ones() as i32;
            let mut y = x.clone();
            for (i, v) in y.iter_mut().enumerate() {
                if mask >> i & 1 != 0 {
                    *v = -*v;
                }
            }
            let d = direct(&y);
            let mut j = 0;
            for k in 1..=n / 2 {
                j += ((mask >> (k - 1) & 1) + (mask >> (n - k) & 1)) as i32;
                for (lag, incidences) in [(k, 2 * h - j), (n - k, j)] {
                    let delta = d[lag - 1] - c[lag - 1];
                    assert_eq!((delta - 2 * incidences).rem_euclid(4), 0);
                    assert!(delta.abs() <= 2 * incidences);
                }
            }
        }
    }
    #[test]
    fn count_and_marginal_score() {
        const N: usize = 128;
        let g = Geometry::new::<N>(21, 5);
        let mut available = [2; N / 2];
        available[0] = 0;
        available[17] = 1;
        available[N / 2 - 1] = 1;
        let mut c = [0; MAX];
        for h in 1..=15 {
            let mut expected = 1.;
            for i in 0..h {
                expected *= (N - 4 - i) as f64 / (i + 1) as f64;
            }
            let w = unsafe { g.weight::<N, 2>(&c, &available, h) };
            // At zero all rows for <= 10 incident changes are free.
            if h <= 5 {
                assert!((w / expected - 1.).abs() < 1e-10);
            }
            if h < 8 {
                assert_eq!(w, unsafe { g.weight::<N, 1>(&c, &available, h) });
            }
        }
        for k in [5, 30, 64, 78, 110] {
            c[k - 1] = if k % 2 == 0 { 22 } else { -21 };
        }
        for h in 1..=15 {
            let mut f = vec![0.; h + 1];
            f[0] = 1.;
            for k in 1..=N / 2 {
                for _ in 0..available[k - 1] {
                    for j in (1..=h).rev() {
                        f[j] += f[j - 1];
                    }
                }
                for (j, y) in f.iter_mut().enumerate() {
                    *y *= g.odds[c[k - 1].unsigned_abs() as usize][31 - 2 * h + j];
                    if k != N / 2 {
                        *y *= g.odds[128 + c[N - k - 1].unsigned_abs() as usize][j];
                    }
                }
            }
            let w = unsafe { g.weight::<N, 2>(&c, &available, h) };
            assert!((w / f[h] - 1.).abs() < 1e-10);
            if h < 8 {
                assert_eq!(w, unsafe { g.weight::<N, 1>(&c, &available, h) });
            }
        }
    }
}
