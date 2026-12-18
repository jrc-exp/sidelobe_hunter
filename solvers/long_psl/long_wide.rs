//! Signed 16-bit lags with the same byte-domain projection over signs.
//! A large lag needs a larger lookup table, not a larger shuffle index.
//! There are still only five possible changes per lag.
use super::*;

pub(crate) const BINS: usize = if cfg!(long_1m) {
    1536
} else if cfg!(long_256k) {
    768
} else if cfg!(long_64k) {
    384
} else {
    256
};

pub(crate) const fn stride(n: usize) -> usize {
    if n > 524416 {
        4096
    } else if n > 262272 {
        2048
    } else if n > 131200 {
        1024
    } else if n > 65664 {
        512
    } else {
        64
    }
}

#[derive(Clone)]
pub(crate) struct Group {
    pub(crate) values: [u16; BINS],
    first: i32,
}

impl Group {
    pub(crate) fn pack(values: [u16; BINS]) -> Self {
        let first = values.iter().position(|&v| v != 0).unwrap_or(BINS) as i32;
        Self { values, first }
    }
}

impl Scanner {
    // Every site sees at most two incident edges per lag, at most one
    // from the midpoint onward. Price those outcomes with full precision.
    // Expand a row only if its contributions differ between sites.
    pub(crate) unsafe fn wide<const N: usize>(&mut self, s: &State, tables: &[Group], cap: i32) {
        let band = stride(N);
        assert!(cap <= BINS as i32 - 10 && N % 128 == 0 && tables.len() == N.div_ceil(band));
        let mut upper = 0u64;
        self.active.clear();
        let mut baseline = 0;
        let mut max_lag = _mm512_setzero_si512();
        for b in 0..N / 64 {
            let group = &tables[64 * b / band];
            // One extra two-sided case in the band containing k=N/2
            // is harmless. That index cannot occur in the projected row.
            let u = if b < N / 128 { 2 } else { 1 };
            let cut = _mm512_set1_epi16((group.first - 2 * u - 1) as i16);
            let base = s.full.as_ptr().add(64 * b);
            let a = _mm512_abs_epi16(_mm512_loadu_si512(base.cast()));
            let b2 = _mm512_abs_epi16(_mm512_loadu_si512(base.add(32).cast()));
            max_lag = _mm512_max_epu16(max_lag, _mm512_max_epu16(a, b2));
            let mut pending = _mm512_cmpgt_epi16_mask(a, cut) as u64
                | ((_mm512_cmpgt_epi16_mask(b2, cut) as u64) << 32);
            if b + 1 == N / 64 {
                pending &= u64::MAX >> 1;
            }
            while pending != 0 {
                let k = 64 * b + pending.trailing_zeros() as usize + 1;
                pending &= pending - 1;
                let c = s.full[k - 1] as i32;
                assert!(
                    c.unsigned_abs() as usize <= BINS - 5,
                    "lag exceeds the wide forecast range"
                );
                let price = |d: i32| group.values[(c - 2 * d).unsigned_abs() as usize];
                let center = price(0);
                if N > 131072 {
                    upper += u64::from((-u..=u).map(price).max().unwrap());
                    assert!(upper < i32::MAX as u64 - 1, "price sum exceeds i32");
                }
                if (1..=u).all(|z| price(-z) == center && price(z) == center) {
                    baseline += center as i32;
                } else {
                    self.active.push(
                        k,
                        u,
                        [center, price(1), price(2), 0, 0, 0, price(-2), price(-1)],
                    );
                }
            }
        }
        assert_eq!(
            _mm512_cmpgt_epu16_mask(max_lag, _mm512_set1_epi16((BINS - 5) as i16)),
            0,
            "forecast needs four units of headroom in the price table"
        );
        self.hit[..N / 64].fill(0);
        // If any lag exceeds T+4 then no single move can meet the cap.
        // Use full signed lags for the feasibility mask, including caps over 127.
        if _mm512_cmpgt_epu16_mask(max_lag, _mm512_set1_epi16((cap + 4) as i16)) == 0 {
            for i in 0..N {
                self.signs[MAX + i] = (s.x[i] / 2) as i16;
            }
            self.ordered_survivors::<N>(s, cap);
        }
        self.active.scan::<N, 2>(s, baseline, &mut self.cost);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_lag_cap_survives_above_127() {
        const N: usize = 384;
        let mut x = [0; MAX];
        for i in 0..N / 2 {
            let a = if mix(i as u64) & 1 == 0 { 1 } else { -1 };
            x[i] = a;
            x[i + N / 2] = a;
        }
        let state = State::new::<N>(&x);
        assert_eq!(state.full[N / 2 - 1], 192);
        let rows = vec![Group::pack([0; BINS]); N / 64];
        let mut scan = Scanner::new();
        for t in [189, 190, 192] {
            unsafe {
                scan.wide::<N>(&state, &rows, t);
            }
            for i in 0..N {
                let mut child = state.clone();
                child.flip::<N>(i);
                let feasible = child.quality::<N>(t).0 <= t;
                assert_eq!(feasible, t >= 190);
                assert_eq!((scan.hit[i / 64] >> (i % 64)) & 1 != 0, feasible);
            }
        }
    }
    #[test]
    fn wide_rows_match_every_flip() {
        const N: usize = 256;
        for pass in 0..6 {
            let mut x = [0; MAX];
            for i in 0..N {
                x[i] = if mix((pass * N + i) as u64) % 100 < (if pass == 0 { 4 } else { 50 }) {
                    1
                } else {
                    -1
                };
            }
            if pass & 1 == 1 {
                x[0] = 0;
                x[N - 1] = 0;
            }
            let state = State::new::<N>(&x);
            if pass == 0 {
                assert!(state.full[..N].iter().any(|&v| v > 127));
            }
            let rows: Vec<_> = (0..N / 64)
                .map(|i| {
                    Group::pack(std::array::from_fn(|c| {
                        if c < pass * 10 {
                            0
                        } else {
                            (mix((i * 256 + c) as u64) % 16384) as u16
                        }
                    }))
                })
                .collect();
            let mut scan = Scanner::new();
            let t = if pass == 0 {
                state.quality::<N>(180).0 - 1
            } else if pass > 1 {
                50
            } else {
                30
            };
            unsafe {
                scan.wide::<N>(&state, &rows, t);
            }
            for i in 0..N {
                if x[i] == 0 {
                    continue;
                }
                let mut child = state.clone();
                child.flip::<N>(i);
                let want: i32 = child.full[..N - 1]
                    .iter()
                    .enumerate()
                    .map(|(j, c)| rows[j / 64].values[c.unsigned_abs() as usize] as i32)
                    .sum();
                assert_eq!(scan.cost[i], want);
                assert_eq!(
                    (scan.hit[i / 64] >> (i % 64)) & 1 != 0,
                    child.quality::<N>(t).0 <= t
                );
            }
        }
    }
}
