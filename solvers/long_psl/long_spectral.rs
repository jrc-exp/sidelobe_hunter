//! FFT shortlist for the fixed-horizon solver.
//! The continuous projection omits a quadratic neighbor term.
//! Rescore the shortlist with the original integer lag contributions.
use super::*;
#[cfg(not(scalar_projection))]
#[path = "long_projection.rs"]
mod projection;
#[path = "long_toeplitz.rs"]
mod transform;
pub(super) struct Projector {
    n: usize,
    start: usize,
    end: usize,
    fft: transform::Transform,
    weights: Vec<f32>,
    guess: Vec<f32>,
    keys: Vec<u64>,
    #[cfg(scalar_projection)]
    edge: Vec<i64>,
    #[cfg(scalar_projection)]
    both: Vec<i64>,
    #[cfg(not(scalar_projection))]
    bias: Vec<f32>,
    #[cfg(not(scalar_projection))]
    fraction: Vec<f32>,
    #[cfg(not(scalar_projection))]
    pub(super) selected: Vec<usize>,
    costs: [Vec<i16>; 4],
    guards: Vec<usize>,
}
impl Projector {
    pub(super) fn window(n: usize, tag: &str, left: usize, end: usize) -> Self {
        // Just above a power of two the endpoint correction is cheaper
        // than a larger transform. Otherwise pad the transform arrays
        // only. The physical search block itself stays 128-aligned.
        let block = if (n - 128).is_power_of_two() {
            n - 128
        } else {
            n.next_power_of_two()
        };
        assert!(block.is_power_of_two() && (1024..=MAX).contains(&block));
        assert!(left < end && end <= n && n - (end - left) <= 127);
        // At residue zero, opposite neighbors have a fixed product away
        // from defects. Its value is the character at -1. The omitted
        // quadratic term can accumulate coherently at exactly this site.
        let mut guards = Vec::new();
        if let Some(rest) = tag.strip_prefix('p') {
            let mut p = rest.split('_');
            if let (Some(Ok(prime)), Some(Ok(start))) = (
                p.next().map(str::parse::<usize>),
                p.next().map(str::parse::<usize>),
            ) {
                if prime > 2 {
                    let first = (prime - start % prime) % prime;
                    guards.extend((left + first..end).step_by(prime));
                }
            }
        }
        Self {
            n,
            start: left,
            end,
            fft: transform::Transform::new(block),
            weights: vec![0.; block.max(n)],
            guess: vec![0.; block.max(n)],
            keys: vec![0; n],
            #[cfg(scalar_projection)]
            edge: vec![0; n],
            #[cfg(scalar_projection)]
            both: vec![0; n],
            #[cfg(not(scalar_projection))]
            bias: vec![0.; n],
            #[cfg(not(scalar_projection))]
            fraction: (1..=n)
                .map(|k| {
                    let len = end - left;
                    if 2 * k < len {
                        (len - 2 * k) as f32 / (len - k) as f32
                    } else {
                        0.
                    }
                })
                .collect(),
            #[cfg(not(scalar_projection))]
            selected: Vec::with_capacity(66),
            costs: std::array::from_fn(|_| vec![0; n]),
            guards,
        }
    }
    // Deltas from current price. Two live neighbors only give changes
    // of 0 or +/-4. One neighbor gives +/-2.
    #[inline(always)]
    unsafe fn exact(&self, s: &State, i: usize) -> i32 {
        let x = s.x.as_ptr().add(i + 1);
        let y = s.rev.as_ptr().add(self.n - i);
        let p = s.x[i];
        let lo = (i - self.start).min(self.end - 1 - i);
        let hi = self.end - self.start - 1 - lo;
        let mut sums = _mm512_setzero_si512();
        let one = _mm512_set1_epi16(1);
        let a = _mm256_set1_epi8(2 * p);
        let b = _mm256_set1_epi8(-2 * p);
        let c = _mm256_set1_epi8(p);
        let d = _mm256_set1_epi8(-p);
        let [c0, c1, c2, c3] = self.costs.each_ref().map(|v| v.as_ptr());
        for base in (0..hi).step_by(32) {
            let q = _mm256_add_epi8(
                _mm256_loadu_si256(x.add(base).cast()),
                _mm256_loadu_si256(y.add(base).cast()),
            );
            let mut v = _mm512_setzero_si512();
            if base < lo {
                v = _mm512_maskz_loadu_epi16(_mm256_cmpeq_epi8_mask(q, a), c3.add(base).cast());
                v = _mm512_mask_loadu_epi16(v, _mm256_cmpeq_epi8_mask(q, b), c0.add(base).cast());
            }
            if base + 32 > lo {
                v = _mm512_mask_loadu_epi16(v, _mm256_cmpeq_epi8_mask(q, c), c2.add(base).cast());
                v = _mm512_mask_loadu_epi16(v, _mm256_cmpeq_epi8_mask(q, d), c1.add(base).cast());
            }
            sums = _mm512_dpwssd_epi32(sums, v, one);
        }
        _mm512_reduce_add_epi32(sums)
    }
    // The rough ordering can miss a good edit. Never select a site or
    // accept a solution solely on the transformed value. This routine is
    // used only when the current peak exceeds T+4, which rules out all
    // single-site hits. The caller uses a full scan for close finishes.
    pub(super) unsafe fn rank<const N: usize>(
        &mut self,
        s: &State,
        tab: &[Group],
        lock: &Mask,
        take: usize,
        fast: &mut long_rank::Scanner,
    ) {
        let band = long_rank::wide::stride(N);
        assert!(N == self.n && N <= MAX && tab.len() == N.div_ceil(band));
        #[cfg(not(scalar_projection))]
        let base = {
            assert!((4..N).contains(&take));
            let base = self.prepare::<N>(s, tab, band);
            self.fft.apply(&s.x, &self.weights, &mut self.guess);
            self.predicted_keys();
            base
        };
        #[cfg(scalar_projection)]
        let base = {
            let mut upper = 0i64;
            let length = self.end - self.start;
            assert!((4..N).contains(&take));
            let mut one = 0i64;
            let mut more = 0i64;
            let mut base = 0i32;
            // Prices at C+4,C+2,C,C-2,C-4. The projected slope is the
            // incidence-weighted average of the one- and two-edge slopes.
            // The two prefix sums retain the exact mean for every position.
            let [c0, c1, c2, c3] = &mut self.costs;
            let full = &s.full[..N];
            for idx in 0..N - 1 {
                let k = idx + 1;
                let row = &tab[idx / band].values;
                let c = full[idx] as i32;
                assert!(c.unsigned_abs() as usize <= LEVELS - 5);
                let f = |d: i32| *row.get_unchecked((c + d).unsigned_abs() as usize) as i32;
                let z = f(0);
                let p2 = f(2) - z;
                let m2 = f(-2) - z;
                let p4 = f(4) - z;
                let m4 = f(-4) - z;
                if N > 131072 {
                    upper += i64::from(z + 0.max(m2).max(p2).max(m4).max(p4));
                    assert!(upper < i64::from(i32::MAX) - 1, "price sum exceeds i32");
                }
                base += z;
                c0[idx] = p4 as i16;
                c1[idx] = p2 as i16;
                c2[idx] = m2 as i16;
                c3[idx] = m4 as i16;
                one += i64::from(2 * (m2 + p2));
                more += i64::from(m4 + p4 - 4 * (m2 + p2));
                self.edge[k] = one;
                self.both[k] = more;
                let a = 2 * (m2 - p2);
                let b = m4 - p4;
                self.weights[k] = if 2 * k < length {
                    a as f32 + (b - a) as f32 * ((length - 2 * k) as f32 / (length - k) as f32)
                } else {
                    a as f32
                };
            }
            self.fft.apply(&s.x, &self.weights, &mut self.guess);
            self.keys[..self.start].fill(u64::MAX);
            self.keys[self.end..].fill(u64::MAX);
            for i in self.start..self.end {
                let l = i - self.start;
                let r = self.end - 1 - i;
                let p = self.guess[i] + (self.edge[l] + self.edge[r] + self.both[l.min(r)]) as f32;
                let rank = (p * 4.).round_ties_even() as i32;
                self.keys[i] = (((rank as u32 ^ 0x80000000) as u64) << 32) | i as u64;
            }
            base
        };
        for (j, &word) in lock[..N / 64].iter().enumerate() {
            let mut v = word;
            while v != 0 {
                self.keys[j * 64 + v.trailing_zeros() as usize] = u64::MAX;
                v &= v - 1;
            }
        }
        self.keys.select_nth_unstable(take);
        // The worst price bound above leaves room for this sentinel and the +1 key shift.
        fast.cost[..N].fill(i32::MAX - 1);
        fast.hit[..N / 64].fill(0);
        #[cfg(not(scalar_projection))]
        self.selected.clear();
        for &key in &self.keys[..take] {
            let i = (key as u32) as usize;
            if i < N {
                #[cfg(not(scalar_projection))]
                self.selected.push(i);
                fast.cost[i] = base + self.exact(s, i);
            }
        }
        for &i in &self.guards {
            if lock[i / 64] >> (i % 64) & 1 == 0 {
                #[cfg(not(scalar_projection))]
                {
                    if self.selected.contains(&i) {
                        continue;
                    }
                    self.selected.push(i);
                }
                fast.cost[i] = base + self.exact(s, i);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn symmetric_product_matches_direct_sums() {
        for n in [64usize, 128, 256, 1024, 8192, 65536, 131072, 262144] {
            let mut f = transform::Transform::new(n);
            let x: Vec<i8> = (0..n)
                .map(|j| if mix(j as u64) & 1 != 0 { 2 } else { -2 })
                .collect();
            let mut g: Vec<f32> = (0..n)
                .map(|j| (mix((j + 33) as u64) % 101) as f32 - 50.)
                .collect();
            g[0] = 0.;
            let mut out = vec![0.; n];
            for k in [0, n / 2, n - 1] {
                g[k] = if k > 0 { 29. } else { 0. };
                unsafe {
                    f.apply(&x, &g, &mut out);
                }
                for i in (0..n)
                    .step_by((n / 128).max(1))
                    .chain([n / 2 - 1, n / 2, n - 1])
                {
                    let direct = (0..n)
                        .map(|j| ((x[i] * x[j]) / 4) as i32 * g[i.abs_diff(j)] as i32)
                        .sum::<i32>();
                    assert!((out[i] - direct as f32).abs() < 0.05, "n={n}, index={i}");
                }
            }
        }
    }
    #[cfg(long_256k)]
    #[test]
    fn long_bands_match_direct_scores() {
        fn check<const N: usize>(expected: usize, cap: i32) {
            let band = long_rank::wide::stride(N);
            assert_eq!(band, expected);
            // Synthetic data stress the array geometry separately from
            // computing an O(N^2) autocorrelation. Every band has a few
            // active rows, including its first and last entries.
            let mut s = State {
                x: [0; 2 * MAX],
                rev: [0; 2 * MAX],
                c: [0; MAX],
                full: [0; MAX],
            };
            let mut lock = [0; MAX / 64];
            for i in 0..N {
                let v = if mix(i as u64) & 1 == 0 { 2 } else { -2 };
                s.x[i] = v;
                s.rev[N - 1 - i] = v;
                if i % band < 2 || i % band == band - 1 || i + 128 == N {
                    let a = cap as i16 + ((i / 64) % 19) as i16;
                    s.full[i] = if i % 2 == 0 { a } else { -a };
                }
            }
            s.full[N - 1] = 0;
            lock[1] = 1 << 11;
            let tab: Vec<_> = (0..N.div_ceil(band))
                .map(|b| {
                    Group::pack(std::array::from_fn(|j| {
                        if j + 4 < cap as usize {
                            0
                        } else {
                            (mix((b * 1024 + j) as u64) & 16383) as u16
                        }
                    }))
                })
                .collect();
            let mut projected = Projector::window(N, "raw", 0, N);
            let mut wide = long_rank::Scanner::new();
            let mut short = long_rank::Scanner::new();
            unsafe {
                wide.wide::<N>(&s, &tab, cap);
                projected.rank::<N>(&s, &tab, &lock, 64, &mut short);
            }
            let mut count = 0;
            for i in 0..N {
                if short.cost[i] != i32::MAX - 1 {
                    count += 1;
                    assert_ne!(i, 75);
                    assert_eq!(short.cost[i], wide.cost[i]);
                }
            }
            assert_eq!(count, 64);
            for i in [0, 1, band - 1, band, 65535, 65536, N / 2, N - 1] {
                let score = (1..N)
                    .map(|k| {
                        let a = if k <= i { s.x[i - k] } else { 0 };
                        let b = if k + i < N { s.x[i + k] } else { 0 };
                        let c = s.full[k - 1] as i32 - (s.x[i] * (a + b) / 2) as i32;
                        i64::from(tab[(k - 1) / band].values[c.unsigned_abs() as usize])
                    })
                    .sum::<i64>();
                assert_eq!(wide.cost[i] as i64, score, "N={N}, i={i}");
            }
        }
        check::<131072>(512, 267);
        check::<262144>(1024, 378);
        check::<262272>(1024, 378);
    }
    #[test]
    fn padded_projection_and_exact_score() {
        padded_case::<1152>();
        padded_case::<1792>();
    }
    fn padded_case<const N: usize>() {
        for (left, right) in [(63, 64), (1, 2), (0, 1), (32, 32)] {
            let end = N - right;
            let mut x = [0; MAX];
            for i in left..end {
                x[i] = if mix(i as u64) & 1 == 0 { 1 } else { -1 };
            }
            let mut pr = Projector::window(N, "p1009_1007_-1", left, end);
            assert_eq!(pr.guards, [left + 2, left + 1011]);
            let state = State::new::<N>(&x);
            let rows: Vec<_> = (0..N / 64)
                .map(|b| {
                    Group::pack(std::array::from_fn(|j| {
                        (mix((b * 4096 + 512 + j) as u64) & 16383) as u16
                    }))
                })
                .collect();
            let mut locks = [0; MAX / 64];
            for i in (0..left).chain(end..N) {
                locks[i / 64] |= 1 << (i % 64);
            }
            let mut full = long_rank::Scanner::new();
            let mut few = long_rank::Scanner::new();
            unsafe {
                full.wide::<N>(&state, &rows, 45);
                pr.rank::<N>(&state, &rows, &locks, 32, &mut few);
            }
            let mut kept = 0;
            for i in 0..N {
                if (left..end).contains(&i) {
                    let direct = (left..end)
                        .map(|j| (x[i] * x[j]) as f64 * pr.weights[i.abs_diff(j)] as f64)
                        .sum::<f64>();
                    assert!(
                        (direct - pr.guess[i] as f64).abs() < 2.0,
                        "left={left},i={i}"
                    );
                }
                if few.cost[i] < i32::MAX - 1 {
                    assert!((left..end).contains(&i));
                    assert_eq!(few.cost[i], full.cost[i], "left={left},i={i}");
                    kept += 1;
                }
            }
            assert!((32..=34).contains(&kept));
            for i in left..end {
                let base = state.full[..N - 1]
                    .iter()
                    .enumerate()
                    .map(|(j, c)| rows[j / 64].values[c.unsigned_abs() as usize] as i32)
                    .sum::<i32>();
                assert_eq!(
                    full.cost[i],
                    base + unsafe { pr.exact(&state, i) },
                    "left={left},i={i}"
                );
            }
        }
    }
    #[test]
    fn every_selected_price_is_exact() {
        const N: usize = 1024;
        let mut pr = Projector::window(N, "p1009_1007_-1", 0, N);
        assert_eq!(pr.guards, [2, 1011]);
        let mut scanner = long_rank::Scanner::new();
        for pass in 0..4 {
            let mut x = [0; MAX];
            for i in 0..N {
                x[i] = if mix((i + pass * N) as u64) & 1 == 0 {
                    1
                } else {
                    -1
                };
            }
            let s = State::new::<N>(&x);
            let rows: Vec<_> = (0..N / 64)
                .map(|b| {
                    Group::pack(std::array::from_fn(|j| {
                        (mix((b * 4096 + pass * 512 + j) as u64) & 16383) as u16
                    }))
                })
                .collect();
            let mut locks = [0; MAX / 64];
            locks[0] = 1 << 2;
            unsafe {
                pr.rank::<N>(&s, &rows, &locks, 32, &mut scanner);
            }
            assert!(scanner.cost[1011] < 1 << 30 && scanner.cost[2] == i32::MAX - 1);
            let count = scanner.cost[..N].iter().filter(|&&c| c < 1 << 30).count();
            assert!((32..=33).contains(&count));
            let base = s.full[..N - 1]
                .iter()
                .enumerate()
                .map(|(k, c)| rows[k / 64].values[c.unsigned_abs() as usize] as i32)
                .sum::<i32>();
            for i in 0..N {
                let mut child = s.clone();
                child.flip::<N>(i);
                let want = child.full[..N - 1]
                    .iter()
                    .enumerate()
                    .map(|(k, c)| rows[k / 64].values[c.unsigned_abs() as usize] as i32)
                    .sum::<i32>();
                assert_eq!(base + unsafe { pr.exact(&s, i) }, want, "site {i}");
                if scanner.cost[i] < 1 << 30 {
                    assert_eq!(scanner.cost[i], want);
                }
            }
        }
    }
}
