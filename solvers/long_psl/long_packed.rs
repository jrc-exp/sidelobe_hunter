//! Exact bit-parallel counterpart of the byte lag tests.
//! A bit represents a possible sign edit. We use AVX-512 VBMI2
//! double shifts to get all left/right neighbors of 512 sites at once.
//! Only the pruning masks use this representation. Leaf checks and
//! updates of the actual autocorrelations stay in signed bytes.
use super::*;

const K: usize = W / 64;
#[derive(Clone)]
#[repr(align(64))]
pub(super) struct Bits {
    neg: [u64; 3 * K],
    valid: [u64; 3 * K],
}

impl Bits {
    // With N <= 64*B, k >= 32*B and blocks of 512 aligned at
    // the midpoint, the first half can only have right neighbors and
    // the second half only left neighbors. Return good and bad products.
    #[inline(always)]
    pub(super) unsafe fn across<const B: usize>(
        &self,
        w: usize,
        k: usize,
        sign: u64,
    ) -> [__m512i; 2] {
        debug_assert!(B % 16 == 0 && w % 8 == 0 && w < B && k >= 32 * B);
        let base = W + w * 64;
        let i = if w < B / 2 { base + k } else { base - k };
        let a = _mm512_xor_si512(
            _mm512_loadu_si512(self.neg.as_ptr().add(K + w).cast()),
            _mm512_set1_epi64(sign as i64),
        );
        let diff = _mm512_xor_si512(chunk(self.neg.as_ptr(), i), a);
        let legal = chunk(self.valid.as_ptr(), i);
        [
            _mm512_andnot_si512(diff, legal),
            _mm512_and_si512(diff, legal),
        ]
    }
    pub(super) fn new() -> Self {
        Self {
            neg: [0; 3 * K],
            valid: [0; 3 * K],
        }
    }
    pub(super) fn init(&mut self, n: usize, negative: &Set) {
        self.neg[K..2 * K].copy_from_slice(negative);
        for w in 0..K {
            self.valid[K + w] = prefix(n.saturating_sub(w * 64).min(64));
        }
    }
    pub(super) fn toggle(&mut self, i: usize) {
        self.neg[K + i / 64] ^= 1u64 << (i & 63);
    }

    // For each possible site, which products with its left and right
    // neighbors agree or disagree with the requested sign?
    #[inline(always)]
    pub(super) unsafe fn products(&self, w: usize, k: usize, sign: u64) -> [__m512i; 4] {
        let p = self.neg.as_ptr();
        let v = self.valid.as_ptr();
        let base = W + 64 * w;
        let a = _mm512_xor_si512(
            _mm512_loadu_si512(p.add(K + w).cast()),
            _mm512_set1_epi64(sign as i64),
        );
        let dl = _mm512_xor_si512(chunk(p, base - k), a);
        let dr = _mm512_xor_si512(chunk(p, base + k), a);
        let vl = chunk(v, base - k);
        let vr = chunk(v, base + k);
        [
            _mm512_andnot_si512(dl, vl),
            _mm512_andnot_si512(dr, vr),
            _mm512_and_si512(dl, vl),
            _mm512_and_si512(dr, vr),
        ]
    }
}

#[inline(always)]
unsafe fn chunk(p: *const u64, i: usize) -> __m512i {
    let v = p.add(i / 64);
    let a = _mm512_loadu_si512(v.cast());
    let b = _mm512_loadu_si512(v.add(1).cast());
    _mm512_shrdv_epi64(a, b, _mm512_set1_epi64((i & 63) as i64))
}

impl State {
    // theta is in units of 2*x[i]*(x[i-k]+x[i+k]).
    // Missing neighbors contribute zero. The negated center sign
    // converts a negative autocorrelation into a positive one.
    #[inline(always)]
    pub(super) unsafe fn intersect<const B: usize>(
        &self,
        live: &mut Set,
        k: usize,
        sign: u64,
        theta: i32,
    ) -> i32 {
        assert!(B % 8 == 0 && B <= K && k > 0 && k < W);
        debug_assert!((-3..=4).contains(&theta));
        let mut sums = _mm512_setzero_si512();
        if !cfg!(full_neighbors) && B % 16 == 0 && k >= B * 32 && (-1..=2).contains(&theta) {
            for w in (0..B).step_by(8) {
                let [good, bad] = self.bits.across::<B>(w, k, sign);
                let prior = _mm512_loadu_si512(live.as_ptr().add(w).cast());
                let mask = if theta > 0 {
                    _mm512_and_si512(prior, good)
                } else {
                    _mm512_andnot_si512(bad, prior)
                };
                _mm512_storeu_si512(live.as_mut_ptr().add(w).cast(), mask);
                sums = _mm512_add_epi64(sums, _mm512_popcnt_epi64(mask));
            }
            return _mm512_reduce_add_epi64(sums) as i32;
        }
        for w in (0..B).step_by(8) {
            let [good_l, good_r, bad_l, bad_r] = self.bits.products(w, k, sign);
            let plus = _mm512_or_si512(good_l, good_r);
            let minus = _mm512_or_si512(bad_l, bad_r);
            let prior = _mm512_loadu_si512(live.as_ptr().add(w).cast());
            let mask = if theta >= 3 {
                _mm512_and_si512(prior, _mm512_and_si512(good_l, good_r))
            } else if theta >= 1 {
                _mm512_and_si512(prior, _mm512_andnot_si512(minus, plus))
            } else if theta >= -1 {
                _mm512_andnot_si512(_mm512_andnot_si512(plus, minus), prior)
            } else {
                _mm512_andnot_si512(_mm512_and_si512(bad_l, bad_r), prior)
            };
            _mm512_storeu_si512(live.as_mut_ptr().add(w).cast(), mask);
            sums = _mm512_add_epi64(sums, _mm512_popcnt_epi64(mask));
        }
        _mm512_reduce_add_epi64(sums) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn verify<const B: usize>(n: usize) {
        let mut seed = 52155u64;
        let mut x: Vec<i8> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(0x2545f4914f6cdd1d).wrapping_add(1);
                if seed >> 63 == 0 {
                    -1
                } else {
                    1
                }
            })
            .collect();
        let mut state = State::from_signs(&x);
        for &i in &[n - 2, 0, n / 2, 63, 64, n / 5, 64, n - 1] {
            state.toggle(i);
            x[i] *= -1;
            for k in [
                1,
                2,
                63,
                64,
                65,
                127,
                n / 4,
                n / 2 - 1,
                n / 2,
                n / 2 + 1,
                n - 65,
                n - 64,
                n - 63,
                n - 2,
                n - 1,
            ] {
                for theta in -3..=4 {
                    for sign in [0, u64::MAX] {
                        let mut live = [0; K];
                        let mut expected = [0; K];
                        for j in 0..n {
                            if (j + k) % 7 == 1 {
                                continue;
                            }
                            live[j / 64] |= 1u64 << (j & 63);
                            let l = if j >= k { x[j - k] } else { 0 };
                            let r = if j + k < n { x[j + k] } else { 0 };
                            let f = if sign == 0 { 2 } else { -2 };
                            if f * (x[j] * (l + r)) as i32 >= theta {
                                expected[j / 64] |= 1u64 << (j & 63);
                            }
                        }
                        let got = unsafe { state.intersect::<B>(&mut live, k, sign, theta) };
                        assert_eq!(live, expected, "n {n} i {i} k {k} theta {theta}");
                        assert_eq!(got, live.iter().map(|v| v.count_ones() as i32).sum::<i32>());
                    }
                }
            }
        }
    }
    #[test]
    fn exact_masks() {
        verify::<8>(449);
        verify::<8>(512);
        if W >= 4096 {
            verify::<16>(1024);
            verify::<32>(2048);
            verify::<64>(4096);
        }
    }
}
