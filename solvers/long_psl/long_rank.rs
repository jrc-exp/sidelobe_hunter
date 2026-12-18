//! Transpose the expensive neighborhood scan. For fixed lag k, the new
//! signed C is C[k] - 2*d, d = x[i]*(x[i-k]+x[i+k]) in -2..2.
//! Broadcast the five prices to all sites, ignoring constant rows. The
//! separate feasibility intersection is exact, even where all prices
//! round to zero. No change to the move order or the hit criterion.
use super::*;

#[cfg(byte_rows)]
#[path = "long_byte.rs"]
mod bytes;
#[cfg(wide_forecast)]
#[path = "long_wide.rs"]
pub(super) mod wide;
#[cfg(not(byte_rows))]
struct Row {
    lag: usize,
    w: [u16; 8],
}

pub(super) struct Scanner {
    signs: [i16; 3 * MAX],
    #[cfg(not(byte_rows))]
    active: Vec<Row>,
    #[cfg(byte_rows)]
    active: bytes::Bytes,
    pub(super) cost: [i32; MAX],
    pub(super) hit: [u64; MAX / 64],
}

impl Scanner {
    pub(super) fn new() -> Self {
        Self {
            signs: [0; 3 * MAX],
            #[cfg(not(byte_rows))]
            active: Vec::with_capacity(MAX),
            #[cfg(byte_rows)]
            active: bytes::Bytes::new(),
            cost: [0; MAX],
            hit: [0; MAX / 64],
        }
    }
    // Recompute the independent catch only for sites still compatible
    // with the highest lags. All lanes represent candidate sites.
    #[cfg(not(row_filter))]
    unsafe fn survivors<const N: usize>(&mut self, s: &State, cap: i32) {
        let mut neg = [0u32; MAX / 32];
        for (b, m) in neg[..N / 32].iter_mut().enumerate() {
            *m = _mm512_movepi16_mask(_mm512_loadu_si512(
                self.signs.as_ptr().add(MAX + 32 * b).cast(),
            ));
        }
        self.hit[..N / 64].fill(!0);
        let cap16 = _mm512_set1_epi16(cap as i16);
        for k in (1..N).rev() {
            let c = s.c[k - 1] as i32;
            if c.abs() + (if 2 * k >= N { 2 } else { 4 }) <= cap {
                continue;
            }
            let target = _mm512_set1_epi16(c as i16);
            let mut any = 0;
            for b in 0..N / 64 {
                if self.hit[b] == 0 {
                    continue;
                }
                let mut mask = 0u64;
                for j in 0..2 {
                    let ptr = self.signs.as_ptr().add(MAX + 64 * b + 32 * j);
                    let q = _mm512_add_epi16(
                        _mm512_loadu_si512(ptr.add(k).cast()),
                        _mm512_loadu_si512(ptr.sub(k).cast()),
                    );
                    let d = _mm512_add_epi16(q, q);
                    let y = _mm512_mask_add_epi16(
                        _mm512_sub_epi16(target, d),
                        neg[2 * b + j],
                        target,
                        d,
                    );
                    mask |=
                        (_mm512_cmple_epi16_mask(_mm512_abs_epi16(y), cap16) as u64) << (32 * j);
                }
                self.hit[b] &= mask;
                any |= self.hit[b];
            }
            if any == 0 {
                return;
            }
        }
    }
    // A row with |C| > cap + (4 or 2) rules out every site.
    // Test strictly violated lags first. Rows at or just below the cap
    // can still disqualify a site, so make a second pass for survivors.
    #[cfg(row_filter)]
    unsafe fn ordered_survivors<const N: usize>(&mut self, s: &State, cap: i32) {
        let mut urgent = [0u64; MAX / 64];
        let mut rest = urgent;
        self.hit[..N / 64].fill(0);
        if cap < 0 {
            return;
        }
        #[cfg(wide_forecast)]
        for b in 0..N / 64 {
            let ptr = s.full.as_ptr().add(64 * b);
            let a = _mm512_abs_epi16(_mm512_loadu_si512(ptr.cast()));
            let d = _mm512_abs_epi16(_mm512_loadu_si512(ptr.add(32).cast()));
            let above = |t: i32| {
                let cut = _mm512_set1_epi16(t as i16);
                _mm512_cmpgt_epi16_mask(a, cut) as u64
                    | ((_mm512_cmpgt_epi16_mask(d, cut) as u64) << 32)
            };
            let u = if b < N / 128 { 4 } else { 2 };
            if above(cap + u) != 0 {
                return;
            }
            urgent[b] = above(cap);
            rest[b] = above(cap - u) & !urgent[b];
        }
        #[cfg(not(wide_forecast))]
        for b in 0..N / 64 {
            let a = _mm512_abs_epi8(_mm512_loadu_si512(s.c.as_ptr().add(64 * b).cast()));
            let u = if b < N / 128 { 4 } else { 2 };
            if _mm512_cmpgt_epu8_mask(a, _mm512_set1_epi8((cap + u) as i8)) != 0 {
                return;
            }
            urgent[b] = _mm512_cmpgt_epu8_mask(a, _mm512_set1_epi8(cap as i8));
            rest[b] = _mm512_cmpgt_epi8_mask(a, _mm512_set1_epi8((cap - u) as i8)) & !urgent[b];
        }
        rest[N / 64 - 1] &= u64::MAX >> 1;
        let mut neg = [0u32; MAX / 32];
        for (b, m) in neg[..N / 32].iter_mut().enumerate() {
            *m = _mm512_movepi16_mask(_mm512_loadu_si512(
                self.signs.as_ptr().add(MAX + 32 * b).cast(),
            ));
        }
        self.hit[..N / 64].fill(!0);
        let cap16 = _mm512_set1_epi16(cap as i16);
        for active in [&urgent, &rest] {
            for w in (0..N / 64).rev() {
                let mut lags = active[w];
                while lags != 0 {
                    let j = 63 - lags.leading_zeros() as usize;
                    lags ^= 1u64 << j;
                    let k = 64 * w + j + 1;
                    #[cfg(wide_forecast)]
                    let target = _mm512_set1_epi16(s.full[k - 1]);
                    #[cfg(not(wide_forecast))]
                    let target = _mm512_set1_epi16(s.c[k - 1] as i16);
                    let mut any = 0;
                    for b in 0..N / 64 {
                        if self.hit[b] == 0 {
                            continue;
                        }
                        let mut mask = 0u64;
                        for u in 0..2 {
                            let ptr = self.signs.as_ptr().add(MAX + 64 * b + 32 * u);
                            let q = _mm512_add_epi16(
                                _mm512_loadu_si512(ptr.add(k).cast()),
                                _mm512_loadu_si512(ptr.sub(k).cast()),
                            );
                            let d = _mm512_add_epi16(q, q);
                            let y = _mm512_mask_add_epi16(
                                _mm512_sub_epi16(target, d),
                                neg[2 * b + u],
                                target,
                                d,
                            );
                            mask |= (_mm512_cmple_epi16_mask(_mm512_abs_epi16(y), cap16) as u64)
                                << (32 * u);
                        }
                        self.hit[b] &= mask;
                        any |= self.hit[b];
                    }
                    if any == 0 {
                        return;
                    }
                }
            }
        }
    }
    pub(super) unsafe fn scan<const N: usize>(&mut self, s: &State, w: &Weights, cap: i32) -> bool {
        self.screen::<N>(s, w, cap, 0)
    }
    // Optional pass for choosing a shortlist only. Dropping rows with
    // small prices never changes the independent exact feasibility test.
    pub(super) unsafe fn screen<const N: usize>(
        &mut self,
        s: &State,
        w: &Weights,
        cap: i32,
        cutoff: u16,
    ) -> bool {
        assert!(N <= MAX && N % 128 == 0);
        let mut baseline = 0;
        #[cfg(chance_rows)]
        if let Some(g) = &w.groups {
            baseline += g[N / 64 - 1].values[0] as i32;
        }
        self.active.clear();
        let first = w.values.iter().position(|&v| v != 0).unwrap_or(128) as i32;
        for b in 0..N / 64 {
            #[cfg(all(row_filter, chance_rows))]
            let mut pending = {
                let a = _mm512_abs_epi8(_mm512_loadu_si512(s.c.as_ptr().add(b * 64).cast()));
                let threshold = if let Some(g) = &w.groups {
                    let ix = match cutoff {
                        16 => 1,
                        32 => 2,
                        64 => 3,
                        128 => 4,
                        256 => 5,
                        _ => 0,
                    };
                    g[b].first_over[ix]
                } else {
                    first
                };
                let min = (threshold - if b < N / 128 { 4 } else { 2 }).max(0);
                _mm512_cmpge_epu8_mask(a, _mm512_set1_epi8(min as i8))
            };
            #[cfg(not(all(row_filter, chance_rows)))]
            let mut pending = u64::MAX;
            if b + 1 == N / 64 {
                pending &= u64::MAX >> 1;
            }
            while pending != 0 {
                let k = 64 * b + pending.trailing_zeros() as usize + 1;
                pending &= pending - 1;
                let c = s.c[k - 1] as i32;
                let u = if 2 * k >= N { 1 } else { 2 };
                #[cfg(chance_rows)]
                let (first, values) = if let Some(g) = &w.groups {
                    let group = &g[(k - 1) / 64];
                    (group.first, &group.values)
                } else {
                    (first, &w.values)
                };
                #[cfg(not(chance_rows))]
                let values = &w.values;
                if c.abs() + 2 * u < first {
                    continue;
                }
                let val = |d: i32| values[(c - 2 * d).unsigned_abs() as usize];
                let center = val(0);
                if cutoff != 0
                    && center.max(val(1)).max(val(-1)) <= cutoff
                    && (u == 1 || val(2).max(val(-2)) <= cutoff)
                {
                    continue;
                }
                let row = [center, val(1), val(2), 0, 0, 0, val(-2), val(-1)];
                if (1..=u).all(|d| val(d) == center && val(-d) == center) {
                    baseline += center as i32;
                } else {
                    #[cfg(not(byte_rows))]
                    self.active.push(Row { lag: k, w: row });
                    #[cfg(byte_rows)]
                    self.active.push(k, u, row);
                }
            }
        }
        // Full-column VBMI is faster when the rows are dense.
        if !cfg!(test) && self.active.len() > if cfg!(byte_rows) { N / 2 } else { N / 3 } {
            return false;
        }
        for i in 0..N {
            self.signs[MAX + i] = (s.x[i] / 2) as i16;
        }
        #[cfg(row_filter)]
        self.ordered_survivors::<N>(s, cap);
        #[cfg(not(row_filter))]
        self.survivors::<N>(s, cap);
        #[cfg(byte_rows)]
        self.active.scan::<N, 2>(s, baseline, &mut self.cost);
        #[cfg(not(byte_rows))]
        for base in (0..N).step_by(128) {
            let z = _mm512_setzero_si512();
            let mut a = [_mm512_set1_epi32(baseline); 4];
            let mut b = a;
            let neg: [u32; 4] = std::array::from_fn(|j| {
                _mm512_movepi16_mask(_mm512_loadu_si512(
                    self.signs.as_ptr().add(MAX + base + 32 * j).cast(),
                ))
            });
            for line in &self.active {
                let k = line.lag;
                let table = _mm512_broadcast_i32x4(_mm_loadu_si128(line.w.as_ptr().cast()));
                for j in 0..4 {
                    let x = self.signs.as_ptr().add(MAX + base + 32 * j);
                    let q = _mm512_add_epi16(
                        _mm512_loadu_si512(x.add(k).cast()),
                        _mm512_loadu_si512(x.sub(k).cast()),
                    );
                    let idx = _mm512_mask_sub_epi16(q, neg[j], z, q);
                    let prices = _mm512_permutexvar_epi16(idx, table);
                    a[j] = _mm512_add_epi32(
                        a[j],
                        _mm512_cvtepu16_epi32(_mm512_castsi512_si256(prices)),
                    );
                    b[j] = _mm512_add_epi32(
                        b[j],
                        _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(prices)),
                    );
                }
            }
            for j in 0..4 {
                let dst = self.cost.as_mut_ptr().add(base + 32 * j);
                _mm512_storeu_si512(dst.cast(), a[j]);
                _mm512_storeu_si512(dst.add(16).cast(), b[j]);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check<const N: usize>(p: usize, offset: usize, t: i32) {
        let mut x = [0; MAX];
        let mut field = vec![-1; p];
        for j in 0..p {
            field[j * j % p] = 1;
        }
        for j in 0..N {
            x[j] = field[(j + offset) % p];
        }
        let mut s = State::new::<N>(&x);
        let mut r = Scanner::new();
        for (j, alpha) in [2, 17, 22, 33, 43, 60, 70, 98].into_iter().enumerate() {
            let m = s.quality::<N>(t).0;
            let cap = if j % 2 == 0 { t } else { m };
            let table = Weights::new(m, alpha, t, j);
            unsafe {
                assert!(r.scan::<N>(&s, &table, cap));
                for i in 0..N {
                    let reference = s.cost::<N, true>(i, &table, _mm512_set1_epi8(cap as i8));
                    assert_eq!(
                        (r.cost[i], r.hit[i / 64] >> (i % 64) & 1 != 0),
                        reference,
                        "N={N}, i={i}, p={alpha}"
                    );
                }
            }
            s.flip::<N>((j * 61 + 19) % N);
        }
    }
    #[test]
    fn every_price_and_catch() {
        check::<1024>(1019, 225, 21);
        check::<2048>(2027, 503, 31);
        check::<4096>(4091, 1047, 45);
    }
    #[cfg(all(chance_rows, shortlist))]
    #[test]
    fn shortlisted_hit_masks_are_exact() {
        let mut x = [0; MAX];
        let h = include_str!("fixtures/n1024_psl22_e98424.json");
        x[..1024].copy_from_slice(
            &parse(
                h.split("\"hex\": \"")
                    .nth(1)
                    .unwrap()
                    .split('"')
                    .next()
                    .unwrap(),
                1024,
            )[..1024],
        );
        x[105] *= -1;
        let s = State::new::<1024>(&x);
        let mut r = Scanner::new();
        let bank = chance::Bank::new::<1024>(21, &[("test", Mode::parse("10_201_5_1"))]);
        for b in [0, 5, 9, 11, 14] {
            let mut w = Weights::new(27, 12, 21, 5);
            w.groups = Some(bank.get(b, 5));
            unsafe {
                assert!(r.scan::<1024>(&s, &w, 22));
                let known = r.hit;
                let costs = r.cost;
                assert_ne!(known[105 / 64] >> (105 % 64) & 1, 0);
                for price in [16, 32, 64, 128, 256] {
                    assert!(r.screen::<1024>(&s, &w, 22, price));
                    assert_eq!(known, r.hit);
                    assert!((0..1024).all(|i| r.cost[i] <= costs[i]));
                }
            }
        }
    }
}
