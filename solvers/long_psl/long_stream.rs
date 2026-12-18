//! Checkpoint the forward forecast, then consume prices in reverse order.
//! Width counts forecast steps in memory and is independent of the beam.
use super::*;
const TILE: usize = 192;
type Values = [f64; LEVELS];

struct Band {
    k: usize,
    laws: Vec<[f64; 5]>,
    checkpoints: Vec<Values>,
}
pub(super) struct Forecast {
    cap: i32,
    n: usize,
    last: usize,
    bands: Vec<Band>,
    cached: usize,
    rows: Vec<Vec<Group>>,
}
#[inline]
fn advance(laws: &[[f64; 5]], f: &Values, out: &mut Values) {
    let edge = |j: usize| -> f64 {
        (0..5)
            .map(|k| laws[j][k] * f[(j + 2 * k).abs_diff(4).min(LEVELS - 1)])
            .sum()
    };
    for j in 0..4 {
        out[j] = edge(j);
    }
    for j in 4..LEVELS - 4 {
        let a = &laws[j];
        out[j] =
            a[0] * f[j - 4] + a[1] * f[j - 2] + a[2] * f[j] + a[3] * f[j + 2] + a[4] * f[j + 4];
    }
    for j in LEVELS - 4..LEVELS {
        out[j] = edge(j);
    }
}

impl Forecast {
    pub(super) fn new(n: usize, cap: i32, last: usize) -> Self {
        let stride = long_rank::wide::stride(n);
        let mut bands = Vec::with_capacity(n.div_ceil(stride));
        let count = last / TILE + 1;
        for left in (0..n).step_by(stride) {
            let k = left + stride.min(n - left) / 2;
            let laws: Vec<_> = (0..LEVELS).map(|j| chance::law(n, k, j, false)).collect();
            let mut f: Values = std::array::from_fn(|j| match j as i32 - cap {
                ..=0 => 1.,
                1 => 0.4,
                _ => 0.,
            });
            let mut g = [0.; LEVELS];
            let mut checkpoints = Vec::with_capacity(count);
            checkpoints.push(f);
            for _ in 1..count {
                for _ in 0..TILE / 2 {
                    advance(&laws, &f, &mut g);
                    advance(&laws, &g, &mut f);
                }
                checkpoints.push(f);
            }
            bands.push(Band {
                k,
                laws,
                checkpoints,
            });
        }
        let rows = (0..TILE).map(|_| Vec::with_capacity(bands.len())).collect();
        Self {
            n,
            cap,
            last,
            bands,
            rows,
            cached: usize::MAX,
        }
    }
    pub(super) fn prices(&mut self, h: usize) -> &[Group] {
        assert!(h <= self.last);
        if self.cached != h / TILE {
            self.cached = h / TILE;
            let begin = self.cached * TILE;
            let end = (self.last + 1 - begin).min(TILE);
            for row in &mut self.rows {
                row.clear();
            }
            for b in &self.bands {
                let mut f = b.checkpoints[self.cached];
                let mut g = [0.; LEVELS];
                for j in 0..end {
                    let t = self.cap;
                    let q =
                        std::array::from_fn(|c| price(370, c, begin + j, t, t, b.k, self.n, f[c]));
                    self.rows[j].push(Group::pack(q));
                    if j + 1 < end {
                        advance(&b.laws, &f, &mut g);
                        std::mem::swap(&mut f, &mut g);
                    }
                }
            }
        }
        &self.rows[h % TILE]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reverse_prices_equal_fresh_forward() {
        let n = 262144;
        let cap = 378;
        let mut a = Forecast::new(n, cap, 391);
        let check = [0, 1, 29, 73, 178, 255];
        let mut samples = Vec::new();
        for g in check {
            let k = 1024 * g + 512;
            let mut f: Values = std::array::from_fn(|j| {
                if j as i32 <= cap {
                    1.
                } else if j as i32 == cap + 1 {
                    0.4
                } else {
                    0.
                }
            });
            let laws: Vec<_> = (0..LEVELS).map(|c| chance::law(n, k, c, false)).collect();
            for h in 0..=391 {
                let row: [u16; LEVELS] =
                    std::array::from_fn(|j| price(370, j, h, cap, cap, k, n, f[j]));
                samples.push((h, g, row));
                f = std::array::from_fn(|c| {
                    (0..5)
                        .map(|j| laws[c][j] * f[(c + 2 * j).abs_diff(4).min(LEVELS - 1)])
                        .sum()
                });
            }
        }
        samples.sort_unstable_by_key(|v| v.0);
        for (h, g, q) in samples.iter().rev() {
            assert_eq!(a.prices(*h)[*g].values, *q);
        }
    }
}
