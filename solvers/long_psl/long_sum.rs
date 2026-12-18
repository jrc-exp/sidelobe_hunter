//! Aggregate necessary condition for exact search. For a chosen set L of
//! violated lags, a site i has signed credit
//! b_i=sum_{k in L} sign(C_k) x_i (x_{i-k} + x_{i+k}).
//! A pair of edited sites can change the sum by at most two additional
//! credits, at the single lag equal to their separation. Consequently any
//! m-site solution needs a site scoring ceil(sum q / m) - (m-1) or more.
//! This mask is an alternative pivot. It must NOT be intersected with a
//! different pivot unless we know that the same site is required for both.
use super::*;

impl State {
    #[inline(never)]
    pub(super) unsafe fn aggregate<const B: usize>(
        &self,
        c: &Corr,
        live: Set,
        old: Set,
        t: i32,
        m: usize,
    ) -> Set {
        let prev = old[..B].iter().map(|w| w.count_ones()).sum::<u32>();
        if prev < 24 {
            return old;
        }
        // 31 terms fit in signed bytes even with doubled signs.
        let mut lags = [0i32; 31];
        let mut demand = 0i32;
        let mut used = 0usize;
        'groups: for high in [true, false] {
            for block in 0..B {
                let a = _mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(block * 64).cast()));
                let strong = _mm512_cmpgt_epu8_mask(a, _mm512_set1_epi8((t + 2) as i8));
                let mut bits = if high {
                    strong
                } else {
                    _mm512_cmpgt_epu8_mask(a, _mm512_set1_epi8(t as i8)) & !strong
                };
                while bits != 0 {
                    let k = 1 + 64 * block + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let v = c[k - 1] as i32;
                    demand += (v.abs() - t + 1) / 2;
                    lags[used] = v.signum() * k as i32;
                    used += 1;
                    if used == lags.len() {
                        break 'groups;
                    }
                }
            }
        }
        let threshold = (demand + m as i32 - 1) / m as i32 - (m as i32 - 1);
        if threshold <= 0 {
            return old;
        }
        if threshold > 2 * used as i32 {
            return [0; W / 64];
        }
        let mut out = [0; W / 64];
        let mut size = 0;
        let cut = _mm512_set1_epi8((threshold * 2) as i8);
        let zero = _mm512_setzero_si512();
        for block in 0..B {
            if live[block] == 0 {
                continue;
            }
            let p = self.x.as_ptr().add(W + 64 * block);
            let mut total = zero;
            for &lag in &lags[..used] {
                let k = lag.unsigned_abs() as usize;
                let l = _mm512_loadu_si512(p.sub(k).cast());
                let r = _mm512_loadu_si512(p.add(k).cast());
                let v = _mm512_add_epi8(l, r);
                total = if lag > 0 {
                    _mm512_add_epi8(total, v)
                } else {
                    _mm512_sub_epi8(total, v)
                };
            }
            let y = _mm512_mask_sub_epi8(total, self.negative[block], zero, total);
            out[block] = live[block] & _mm512_cmpge_epi8_mask(y, cut);
            size += out[block].count_ones();
            if size >= prev {
                return old;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // A planted completion must intersect the proposed first-site set.
    // Start with all sites free, so the small-pivot shortcut never applies.
    fn planted<const B: usize>(json: &str, t: i32) {
        let h = json
            .split("\"hex\": \"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let n = 64 * B;
        let x = parse(n, h);
        let mut seed = 73457u64;
        let mut live = [0; W / 64];
        live[..B].fill(u64::MAX);
        let mut count = 0;
        for m in 2..=9 {
            for _ in 0..24 {
                let mut sites = Vec::new();
                let mut y = x.clone();
                while sites.len() < m {
                    seed = seed.wrapping_mul(0x2545f4914f6cdd1d).wrapping_add(1);
                    let i = (seed >> 32) as usize % n;
                    if sites.contains(&i) {
                        continue;
                    }
                    sites.push(i);
                    y[i] *= -1;
                }
                let (state, c) = State::new(&y, 0);
                let got = unsafe { state.aggregate::<B>(&c, live, live, t, m) };
                assert!(sites.iter().any(|&i| got[i / 64] >> (i % 64) & 1 != 0));
                count += usize::from(live != got);
            }
        }
        assert!(count > 0);
    }

    #[test]
    fn aggregate_pivots_cover_all_plantings() {
        if W >= 4096 {
            planted::<16>(
                include_str!("fixtures/n1024_psl22_e98424.json"),
                22,
            );
            planted::<32>(
                include_str!("fixtures/n2048_psl31_e401392.json"),
                31,
            );
            planted::<64>(
                include_str!("fixtures/n4096_psl45_e1649400.json"),
                45,
            );
        }
    }
}
