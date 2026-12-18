//! Necessary constraints on each possible next edit. For k<N/2 and
//! l>=N-k, a site is either adjacent to at most one lag-k product or
//! outside all lag-l products. Its combined degree is at most two.
//! If m sites solve this node, they can be taken in any order. After
//! each possible first edit, every such pair of directional demands,
//! in units of two, must sum to at most 2(m-1). This also rules out
//! combinations of individually admissible lags with k + l > N.
//!
//! Events contain a lag, a mask negating the sign direction for a
//! negative correlation, and *twice* its integer demand. The prefix
//! maximum over long lags is maintained independently for 64 sites,
//! or for 512 sites using two packed bit masks.
use super::*;
#[derive(Clone, Copy)]
struct Event {
    lag: usize,
    sign: u64,
    price: i8,
    #[cfg(packed)]
    change: i8,
}
impl State {
    #[inline(never)]
    pub(super) unsafe fn coupled_trim<const B: usize>(
        &self,
        c: &Corr,
        t: i32,
        m: usize,
        live: &mut Set,
    ) -> bool {
        self.gate::<B, true>(c, t, m, live)
    }
    #[inline(always)]
    unsafe fn gate<const B: usize, const PACK: bool>(
        &self,
        c: &Corr,
        t: i32,
        m: usize,
        live: &mut Set,
    ) -> bool {
        if m < 3 || self.n != B * 64 || B % 2 != 0 || t < 5 {
            return true;
        }
        let n = B * 64;
        // A shorter list is sufficient for a safe rejection. If a very
        // dense node overflows, fall back to ordinary pruning.
        let mut events = [Event {
            lag: 0,
            sign: 0,
            price: 0,
            #[cfg(packed)]
            change: 0,
        }; 96];
        let mut num = 0usize;
        let mi = m as i32;
        let mut peak = -1;
        let mut end = 0;
        for b in 0..B / 2 {
            // Short lag k uses c[k-1], its partner N-k uses c[N-k-1].
            // The middle lag is already covered by the single-lag test.
            let l = _mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(n - 65 - 64 * b).cast()));
            let mut long =
                _mm512_cmpgt_epu8_mask(l, _mm512_set1_epi8((t - 2) as i8)).reverse_bits();
            let s = _mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(64 * b).cast()));
            let mut short = _mm512_cmpgt_epu8_mask(s, _mm512_set1_epi8((t + 2 * mi - 6) as i8));
            if b + 1 == B / 2 {
                long &= u64::MAX >> 1;
                short &= u64::MAX >> 1;
            }
            while long | short != 0 {
                let j = (long | short).trailing_zeros() as usize;
                let k = 64 * b + j + 1;
                let mask = 1u64 << j;
                if num + 2 > events.len() {
                    return true;
                }
                if long & mask != 0 {
                    long ^= mask;
                    let v = c[n - k - 1] as i32;
                    let q = (v.abs() - t + 1) / 2;
                    // A long demand can change by at most one per site.
                    // More than one below the max cannot dominate it.
                    if q + 1 >= peak {
                        #[cfg(packed)]
                        let change = (q - peak.max(0)) as i8;
                        // A jump by two leaves the incoming demand at
                        // least as large as all earlier ones after any
                        // one edit. Discard the unconsumed long rows only.
                        if !cfg!(full_neighbors) && q > peak.max(0) + 1 {
                            num = end;
                        }
                        peak = peak.max(q);
                        events[num] = Event {
                            lag: n - k,
                            #[cfg(packed)]
                            change,
                            sign: 0u64.wrapping_sub((v < 0) as u64),
                            price: (2 * q) as i8,
                        };
                        num += 1;
                    }
                }
                if short & mask != 0 {
                    short ^= mask;
                    let v = c[k - 1] as i32;
                    let q = (v.abs() - t + 1) / 2;
                    // Short demands below m-2 cannot exceed m-1 after an
                    // edit. Long demands below zero cannot become positive.
                    // A combined increase is at most two. We're free to skip
                    // any pair; all constraints retained here are necessary.
                    if peak >= 0 && q + peak >= 2 * mi - 3 {
                        if q + peak > 2 * mi {
                            return false;
                        }
                        events[num] = Event {
                            lag: k,
                            #[cfg(packed)]
                            change: (q + peak - 2 * mi + 2) as i8,
                            sign: 0u64.wrapping_sub((v < 0) as u64),
                            price: (2 * q) as i8,
                        };
                        num += 1;
                        end = num;
                    }
                }
            }
        }
        if end == 0 {
            return true;
        }
        #[cfg(packed)]
        if PACK && B % 8 == 0 && !cfg!(byte_coupled) {
            return self.packed_gate::<B>(&events[..end], m, live);
        }
        // Within a block let all positions try their first edit. The subsequent
        // m-1 edits jointly affect at most 2(m-1) edges at k,j when k+j>=N.
        let zero = _mm512_setzero_si512();
        let limit = _mm512_set1_epi8((4 * (mi - 1)) as i8);
        let mut pop = 0usize;
        for b in 0..B {
            if live[b] == 0 {
                continue;
            }
            let ptr = self.x.as_ptr().add(W + 64 * b);
            let mut needed = zero;
            let mut valid = live[b];
            for e in &events[..end] {
                let k = e.lag;
                let v = _mm512_add_epi8(
                    _mm512_loadu_si512(ptr.sub(k).cast()),
                    _mm512_loadu_si512(ptr.add(k).cast()),
                );
                let y = _mm512_mask_sub_epi8(v, self.negative[b] ^ e.sign, zero, v);
                let residual = _mm512_sub_epi8(_mm512_set1_epi8(e.price), y);
                if k >= n / 2 {
                    needed = _mm512_max_epi8(needed, residual);
                } else {
                    valid &= _mm512_cmple_epi8_mask(_mm512_add_epi8(needed, residual), limit);
                    if valid == 0 {
                        break;
                    }
                }
            }
            live[b] = valid;
            pop += valid.count_ones() as usize;
        }
        pop >= m
    }
    // A site changes each long demand by at most one. Relative to
    // the prefix maximum before editing, the maximum after an edit
    // is thus one lower (low), equal, or one higher (high).
    #[cfg(packed)]
    #[inline(always)]
    unsafe fn packed_gate<const B: usize>(
        &self,
        events: &[Event],
        m: usize,
        live: &mut Set,
    ) -> bool {
        let n = B * 64;
        let mut pop = 0;
        let zeros = _mm512_setzero_si512();
        let ones = _mm512_set1_epi64(-1);
        for b in (0..B).step_by(8) {
            let mut valid = _mm512_loadu_si512(live.as_ptr().add(b).cast());
            if _mm512_test_epi64_mask(valid, valid) == 0 {
                continue;
            }
            let mut high = zeros;
            let mut low = zeros;
            for e in events {
                let k = e.lag;
                if k >= n / 2 {
                    let [plus, minus] = if !cfg!(full_neighbors) && B % 16 == 0 {
                        self.bits.across::<B>(b, k, e.sign)
                    } else {
                        let [gl, gr, bl, br] = self.bits.products(b, k, e.sign);
                        [_mm512_or_si512(gl, gr), _mm512_or_si512(bl, br)]
                    };
                    // The new long demand minus the old prefix maximum.
                    match e.change {
                        -1 => low = _mm512_andnot_si512(minus, low),
                        0 => {
                            high = _mm512_or_si512(high, minus);
                            low = _mm512_and_si512(low, plus);
                        }
                        1 => {
                            low = _mm512_andnot_si512(high, plus);
                            high = minus;
                        }
                        _ => {
                            low = plus;
                            high = minus;
                        }
                    }
                } else {
                    let [gl, gr, bl, br] = self.bits.products(b, k, e.sign);
                    let plus = _mm512_or_si512(gl, gr);
                    let minus = _mm512_or_si512(bl, br);
                    let good = _mm512_andnot_si512(minus, plus);
                    let enough = _mm512_or_si512(plus, _mm512_xor_si512(minus, ones));
                    let both = _mm512_and_si512(gl, gr);
                    let two_bad = _mm512_and_si512(bl, br);
                    // Required short-lag credit is change + high - low.
                    // good, enough, both and !two_bad mean >= 1,0,2,-1.
                    let allowed = match e.change {
                        -1 => _mm512_or_si512(
                            _mm512_or_si512(low, enough),
                            _mm512_xor_si512(ones, _mm512_or_si512(two_bad, high)),
                        ),
                        0 => _mm512_or_si512(
                            good,
                            _mm512_or_si512(
                                _mm512_andnot_si512(high, enough),
                                _mm512_andnot_si512(two_bad, low),
                            ),
                        ),
                        1 => _mm512_or_si512(
                            both,
                            _mm512_or_si512(
                                _mm512_andnot_si512(high, good),
                                _mm512_and_si512(low, enough),
                            ),
                        ),
                        _ => _mm512_or_si512(
                            _mm512_andnot_si512(high, both),
                            _mm512_and_si512(low, good),
                        ),
                    };
                    valid = _mm512_and_si512(valid, allowed);
                    if _mm512_test_epi64_mask(valid, valid) == 0 {
                        break;
                    }
                }
            }
            _mm512_storeu_si512(live.as_mut_ptr().add(b).cast(), valid);
            pop += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(valid));
        }
        pop >= m as i64
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(packed)]
    #[test]
    fn packed_and_byte_paths_agree() {
        let mut r = 1313221u64;
        let mut changes = 0;
        let mut next_random = || {
            r = r.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
            r >> 16
        };
        // Synthetic arrays exercise multiple changes of the prefix
        // maximum, parallel rejections, and both lag parities.
        for trial in 0..1500 {
            let n = 512;
            let x: Vec<i8> = (0..n)
                .map(|_| if next_random() & 1 == 0 { 1 } else { -1 })
                .collect();
            let mut state = State::from_signs(&x);
            let mut live = [0; W / 64];
            live[..8].fill(u64::MAX);
            for j in [0, 1, 68, 256, 441, 511] {
                state.toggle(j);
                live[j / 64] &= !(1u64 << (j % 64));
            }
            let mut c = [0i8; W];
            let m = 3 + trial % 8;
            let t = 19 + trial % 2;
            for _ in 0..trial % 36 + 3 {
                let k = (next_random() as usize % (n - 1)) + 1;
                let q = if k < n / 2 {
                    m - 2 + next_random() as usize % 5
                } else {
                    next_random() as usize % (m + 1)
                };
                let sign = if next_random() & 1 == 0 { 1 } else { -1 };
                c[k - 1] = sign * (t + 2 * q - ((t ^ k) & 1)) as i8;
            }
            let mut a = live;
            let mut b = live;
            unsafe {
                let x = state.gate::<8, false>(&c, t as i32, m, &mut a);
                let y = state.gate::<8, true>(&c, t as i32, m, &mut b);
                assert_eq!(x, y);
            }
            assert_eq!(a, b, "trial {trial}");
            changes += usize::from(a != live);
        }
        assert!(changes >= 100);
    }

    // Every planted site must be allowed first, including placements
    // at the endpoints and adjacent to another edit.
    fn plant<const B: usize>(json: &str, t: i32) {
        let h = json
            .split("\"hex\": \"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let n = B * 64;
        let x = parse(n, h);
        let mut r = 7813997_u64;
        let mut changed = 0usize;
        for m in 3..=10 {
            for trial in 0..12 {
                let mut y = x.clone();
                let mut sites = vec![];
                while sites.len() < m {
                    r = r.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
                    let i = match (sites.len(), trial % 3) {
                        (0, 1) => 0,
                        (1, 1) => n - 1,
                        (2, 1) => 1,
                        (0, 2) => n / 2,
                        (1, 2) => n / 2 - 1,
                        _ => (r >> 32) as usize % n,
                    };
                    if !sites.contains(&i) {
                        sites.push(i);
                        y[i] *= -1;
                    }
                }
                let (s, c) = State::new(&y, 0);
                let mut live = [0; W / 64];
                live[..B].fill(u64::MAX);
                assert!(unsafe { s.coupled_trim::<B>(&c, t, m, &mut live) });
                for i in sites {
                    assert_ne!(live[i / 64] >> (i % 64) & 1, 0, "N={n}, m={m}, i={i}");
                }
                changed += usize::from(live[..B].iter().any(|&word| word != u64::MAX));
            }
        }
        assert!(changed > 0);
    }
    #[test]
    fn planted_first_edits_survive() {
        if W >= 4096 {
            plant::<16>(
                include_str!("fixtures/n1024_psl22_e98424.json"),
                22,
            );
            plant::<32>(
                include_str!("fixtures/n2048_psl31_e401392.json"),
                31,
            );
            plant::<64>(
                include_str!("fixtures/n4096_psl45_e1649400.json"),
                45,
            );
        }
    }

    // Check every rejection against a scalar prefix test on the updated
    // correlations. This also exercises toggles, for which negative[]
    // still contains the original signs but all toggled sites are dead.
    #[test]
    fn scalar_rejection_oracle() {
        const N: usize = 256;
        let mut r = 876564_u64;
        let mut rejected = 0;
        let mut retained = 0;
        for trial in 0..128 {
            let x: Vec<i8> = (0..N)
                .map(|_| {
                    r = r.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(1);
                    if r >> 63 == 0 {
                        1
                    } else {
                        -1
                    }
                })
                .collect();
            let (mut state, mut c) = State::new(&x, 0);
            let mut live = [0; W / 64];
            live[..4].fill(u64::MAX);
            for i in [trial, trial + 128] {
                let mut next = [0i8; W];
                unsafe {
                    state.child::<4>(i, &c, &mut next);
                }
                state.toggle(i);
                c = next;
                live[i / 64] &= !(1u64 << (i % 64));
            }
            let m = trial % 5 + 3;
            let t = (c[..N - 1]
                .iter()
                .map(|v| v.unsigned_abs() as i32)
                .max()
                .unwrap()
                - 2 * m as i32
                - trial as i32 % 5)
                .max(5);
            let mut got = live;
            let survives = unsafe { state.coupled_trim::<4>(&c, t, m, &mut got) };
            let mut possible = 0;
            for i in 0..N {
                if live[i / 64] >> (i % 64) & 1 == 0 {
                    continue;
                }
                let mut next = [0i8; W];
                unsafe {
                    state.child::<4>(i, &c, &mut next);
                }
                let q = |k: usize| ((next[k - 1] as i32).abs() - t + 1).max(0) / 2;
                let mut max_long = 0;
                let mut pass = true;
                for k in 1..N / 2 {
                    max_long = max_long.max(q(N - k));
                    if max_long + q(k) > 2 * m as i32 - 2 {
                        pass = false;
                        break;
                    }
                }
                if pass {
                    possible += 1;
                    retained += 1;
                    if survives {
                        assert_ne!(got[i / 64] >> (i % 64) & 1, 0);
                    }
                } else if !survives || got[i / 64] >> (i % 64) & 1 == 0 {
                    rejected += 1;
                }
            }
            assert!(survives || possible < m);
        }
        assert!(rejected > 0 && retained > 0);
    }
}
