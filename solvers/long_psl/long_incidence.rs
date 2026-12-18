//! Stronger exact branching for small Hamming balls.
//! For lag k let q=ceil((|C|-T)/2). At least q originally agreeing
//! products must change sign. Credit a site with *all* such products
//! incident to it, including ones that would cancel. At a short lag,
//! if m sites remain, at least q-m sites must get full credit of two.
//! At a long lag at least q must get full credit of one. Two mandatory
//! sets requiring a and b choices must share at least a+b-m choices.
use super::*;

fn size<const B: usize>(x: &Set) -> usize {
    x[..B].iter().map(|v| v.count_ones() as usize).sum()
}

fn concentrate<const B: usize>(mut mask: Set, mut required: usize) -> Set {
    // If a completion needs h members, any h-1 may be left out of the
    // pivot list. Those sites stay live for the following levels.
    for word in &mut mask[..B] {
        while required > 1 && *word != 0 {
            *word &= *word - 1;
            required -= 1;
        }
        if required == 1 {
            break;
        }
    }
    mask
}

impl State {
    // With three edits left and a small live set, try up to eight of the
    // longest violated lags before building the full coupled constraints.
    // Some(mask) is a cover, not a restriction on subsequent edits.
    // Some(empty) proves infeasibility. None requests ordinary branching.
    #[cfg(all(quick_pivot, packed))]
    #[inline(always)]
    pub(super) unsafe fn last_three<const B: usize>(
        &self,
        c: &Corr,
        live: Set,
        t: i32,
    ) -> Option<Set> {
        debug_assert!(self.n == 1024 && B == 16);
        let mut best = live;
        let mut slack = usize::MAX;
        let mut required = 3;
        let mut seen = 0;
        'blocks: for b in (B / 2 - 1..B).rev() {
            let a = _mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(64 * b).cast()));
            let mut bad = _mm512_cmpgt_epu8_mask(a, _mm512_set1_epi8(t as i8));
            while bad != 0 {
                let j = 63 - bad.leading_zeros() as usize;
                bad ^= 1 << j;
                let k = 64 * b + j + 1;
                if 2 * k < self.n {
                    break 'blocks;
                }
                let v = c[k - 1] as i32;
                let need = ((v.abs() - t + 1) / 2) as usize;
                if need > 3 {
                    return Some([0; W / 64]);
                }
                let sign = 0u64.wrapping_sub((v < 0) as u64);
                let mut sites = live;
                let count = self.intersect::<B>(&mut sites, k, sign, 1) as usize;
                if count < need {
                    return Some([0; W / 64]);
                }
                if seen != 0 && required + need > 3 {
                    let joint = required + need - 3;
                    let mut both = best;
                    for b in 0..B {
                        both[b] &= sites[b];
                    }
                    let matched = size::<B>(&both);
                    if matched < joint {
                        return Some([0; W / 64]);
                    }
                    if matched - joint < slack {
                        slack = matched - joint;
                        best = both;
                        required = joint;
                    }
                }
                if count - need < slack {
                    slack = count - need;
                    best = sites;
                    required = need;
                }
                seen += 1;
                if slack == 0 || seen == 8 {
                    break 'blocks;
                }
            }
        }
        if slack <= 5 {
            Some(concentrate::<B>(best, required))
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) unsafe fn incidence<const B: usize>(
        &self,
        c: &Corr,
        live: Set,
        t: i32,
        m: usize,
    ) -> Set {
        if m <= 2 {
            return self.cover::<B>(c, live, t);
        }
        let mut best = live;
        let mut required = m;
        let count = size::<B>(&best);
        if count < m {
            return [0; W / 64];
        }
        let mut cost = count - m + 1;
        let n = self.n;
        let mut used_long = false;
        let mut tested = 0;
        for b in (0..B).rev() {
            let val = _mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(64 * b).cast()));
            let short = prefix(((n - 1) / 2).saturating_sub(64 * b).min(64));
            let a = _mm512_cmpgt_epu8_mask(val, _mm512_set1_epi8((t + 2 * m as i32) as i8)) & short;
            let z = if used_long {
                0
            } else {
                _mm512_cmpgt_epu8_mask(val, _mm512_set1_epi8(t as i8)) & !short
            };
            let mut tests = a | if z == 0 {
                0
            } else {
                1u64 << (63 - z.leading_zeros())
            };
            while tests != 0 {
                let j = 63 - tests.leading_zeros() as usize;
                tests ^= 1u64 << j;
                let k = 64 * b + j + 1;
                let x = c[k - 1] as i32;
                let q = ((x.abs() - t + 1) / 2) as usize;
                let long = 2 * k >= n;
                used_long |= long;
                let need = if long { q } else { q - m };
                if need > m {
                    return [0; W / 64];
                }
                let sign = 0u64.wrapping_sub((x < 0) as u64);
                let full = _mm512_set1_epi8(if long { 2 } else { 4 });
                let mut participating = live;
                if cfg!(packed) && B % 8 == 0 {
                    #[cfg(packed)]
                    self.intersect::<B>(&mut participating, k, sign, if long { 2 } else { 4 });
                } else {
                    for (w, word) in participating[..B].iter_mut().enumerate() {
                        if live[w] == 0 {
                            continue;
                        }
                        let p = self.x.as_ptr().add(W + 64 * w);
                        let l = _mm512_loadu_si512(p.sub(k).cast());
                        let r = _mm512_loadu_si512(p.add(k).cast());
                        let v = _mm512_add_epi8(l, r);
                        let y = _mm512_mask_sub_epi8(
                            v,
                            sign ^ self.negative[w],
                            _mm512_setzero_si512(),
                            v,
                        );
                        *word = live[w] & _mm512_cmpeq_epi8_mask(y, full);
                    }
                }
                let cnt = size::<B>(&participating);
                if cnt < need {
                    return [0; W / 64];
                }
                if cnt == need {
                    return concentrate::<B>(participating, need);
                }
                if need + required > m {
                    let mut shared = best;
                    for i in 0..B {
                        shared[i] &= participating[i];
                    }
                    let min = need + required - m;
                    let count = size::<B>(&shared);
                    if count < min {
                        return [0; W / 64];
                    }
                    if count == min {
                        return concentrate::<B>(shared, min);
                    }
                    if count - min + 1 < cost {
                        cost = count - min + 1;
                        required = min;
                        best = shared;
                    }
                }
                if cnt - need + 1 < cost {
                    best = participating;
                    cost = cnt - need + 1;
                    required = need;
                }
                tested += 1;
                if tested >= 5 {
                    return concentrate::<B>(best, required);
                }
            }
        }
        concentrate::<B>(best, required)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Verify counts, not just existence. Compare to all h-subsets of
    // twelve available sites, with the exact quadratic expansion used
    // as an oracle independent of the recursive AVX-512 updates.
    fn verify<const B: usize>(json: &str, t: i32, h: usize) {
        let n = B * 64;
        let bits = json
            .split("\"hex\": \"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let mut x = parse(n, bits);
        let sites = [
            3,
            n - 1,
            n / 2,
            0,
            n / 4,
            n - 7,
            n / 4 + 1,
            n / 2 + 1,
            1,
            n - 2,
            n / 2 - 1,
            n * 3 / 4,
        ];
        let mut live = [0; W / 64];
        for (j, &i) in sites.iter().enumerate() {
            if j < h {
                x[i] = -x[i];
            }
            live[i / 64] |= 1u64 << (i % 64);
        }
        let base = direct(&x);
        let (mut state, c) = State::new(&x, h);
        let mut stats = Stats::default();
        unsafe {
            state.search::<B>(&c, live, t, h, &mut stats);
        }
        let mut hits = 0;
        for s in 0u32..1 << sites.len() {
            if s.count_ones() != h as u32 {
                continue;
            }
            let chosen: Vec<_> = sites
                .iter()
                .enumerate()
                .filter_map(|(j, &i)| (s >> j & 1 == 1).then_some(i))
                .collect();
            let mut y = base.clone();
            for (j, &i) in chosen.iter().enumerate() {
                for k in 1..n {
                    if i >= k {
                        y[k - 1] -= 2 * (x[i] * x[i - k]) as i32;
                    }
                    if i + k < n {
                        y[k - 1] -= 2 * (x[i] * x[i + k]) as i32;
                    }
                }
                for &p in &chosen[..j] {
                    y[p.abs_diff(i) - 1] += 4 * (x[p] * x[i]) as i32;
                }
            }
            if y.iter().all(|a| a.abs() <= t) {
                hits += 1;
            }
        }
        assert!(hits > 0);
        assert_eq!(stats.hits, hits);
    }
    #[cfg(all(quick_pivot, packed))]
    #[test]
    fn three_changes_preserve_known_completions() {
        if W < 1024 {
            return;
        }
        let json = include_str!("fixtures/n1024_psl22_e98424.json");
        let x = parse(
            1024,
            json.split("\"hex\": \"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap(),
        );
        let (s, c) = State::new(&x, 3);
        let mut seed = 782u64;
        let mut triggered = 0;
        for _ in 0..1000 {
            let mut live = [0; W / 64];
            let mut state = s.clone();
            let mut v = c;
            let mut chosen = Vec::new();
            while chosen.len() < 3 {
                seed = seed.wrapping_mul(0x2545F4914F6CDD1D).wrapping_add(1);
                let i = (seed >> 54) as usize;
                if chosen.contains(&i) {
                    continue;
                }
                let mut z = [0; W];
                unsafe {
                    state.child::<16>(i, &v, &mut z);
                }
                state.toggle(i);
                v = z;
                chosen.push(i);
                live[i / 64] |= 1 << (i % 64);
            }
            for _ in 0..(seed % 60) {
                seed = seed.wrapping_mul(0x2545F4914F6CDD1D).wrapping_add(1);
                let j = (seed >> 54) as usize;
                live[j / 64] |= 1 << (j % 64);
            }
            // The candidate sites are unplayed in the *perturbed* input.
            let now: Vec<_> = state.x[W..W + 1024].iter().map(|a| a / 2).collect();
            let base = State::from_signs(&now);
            if let Some(cover) = unsafe { base.last_three::<16>(&v, live, 22) } {
                triggered += 1;
                assert!(size::<16>(&cover) <= 6);
                assert!(chosen.iter().any(|&i| cover[i / 64] >> (i % 64) & 1 != 0));
            }
        }
        assert!(triggered > 100);
    }

    #[test]
    fn planted_active_set_counts() {
        if W >= 4096 {
            for m in [3, 4, 6, 7, 8, 9] {
                verify::<16>(
                    include_str!("fixtures/n1024_psl22_e98424.json"),
                    22,
                    m,
                );
                verify::<32>(
                    include_str!("fixtures/n2048_psl31_e401392.json"),
                    31,
                    m,
                );
                verify::<64>(
                    include_str!("fixtures/n4096_psl45_e1649400.json"),
                    45,
                    m,
                );
            }
        }
    }
}
