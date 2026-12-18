//! AVX-512 evaluation of the same discrete differences and projected
//! site keys as the scalar reference.
use super::*;
impl Projector {
    // Price five possible lag values for sixteen lags at a time.
    // All lie in the same band. The upper outcome at |C|+4 is read
    // as the high half of the word beginning at |C|+3. No gather
    // needs to read a byte outside the table.
    pub(super) unsafe fn prepare<const N: usize>(
        &mut self,
        s: &State,
        tab: &[Group],
        band: usize,
    ) -> i32 {
        let length = self.end - self.start;
        assert!(N <= 1048704 && N % 16 == 0 && band % 16 == 0);
        let [c0, c1, c2, c3] = &mut self.costs;
        let mut sum = _mm512_setzero_si512();
        let mut upper = sum;
        let add = _mm512_add_epi32;
        let sub = _mm512_sub_epi32;
        let zero = sum;
        let two = _mm512_set1_epi32(2);
        let four = _mm512_set1_epi32(4);
        let head = _mm512_set1_epi32((LEVELS - 5) as i32);
        for i in (0..N).step_by(16) {
            let row = tab[i / band].values.as_ptr();
            let c = _mm512_cvtepi16_epi32(_mm256_loadu_si256(s.full.as_ptr().add(i).cast()));
            let neg = _mm512_cmplt_epi32_mask(c, zero);
            let a = _mm512_abs_epi32(c);
            assert_eq!(
                _mm512_cmpgt_epi32_mask(a, head),
                0,
                "forecast range exceeded"
            );
            let load = |idx| {
                _mm512_and_si512(
                    _mm512_i32gather_epi32::<2>(idx, row.cast()),
                    _mm512_set1_epi32(65535),
                )
            };
            let z = load(a);
            let far = _mm512_srli_epi32::<16>(_mm512_i32gather_epi32::<2>(
                add(a, _mm512_set1_epi32(3)),
                row.cast(),
            ));
            let near = load(add(a, two));
            let inner = load(_mm512_abs_epi32(sub(a, two)));
            let back = load(_mm512_abs_epi32(sub(a, four)));
            let live = if i == N - 16 { 0x7fff } else { 0xffff };
            sum = _mm512_mask_add_epi32(sum, live, sum, z);
            if N > 131072 {
                let m = _mm512_max_epi32;
                upper = _mm512_mask_add_epi32(
                    upper,
                    live,
                    upper,
                    m(z, m(m(far, near), m(inner, back))),
                );
            }
            let p4 = sub(_mm512_mask_blend_epi32(neg, far, back), z);
            let p2 = sub(_mm512_mask_blend_epi32(neg, near, inner), z);
            let m2 = sub(_mm512_mask_blend_epi32(neg, inner, near), z);
            let m4 = sub(_mm512_mask_blend_epi32(neg, back, far), z);
            let store = |v: &mut [i16], q| {
                _mm256_storeu_si256(v.as_mut_ptr().add(i).cast(), _mm512_cvtepi32_epi16(q))
            };
            store(c0, p4);
            store(c1, p2);
            store(c2, m2);
            store(c3, m4);
            let a1 = _mm512_slli_epi32::<1>(sub(m2, p2));
            let b = sub(m4, p4);
            let g = _mm512_add_ps(
                _mm512_cvtepi32_ps(a1),
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(sub(b, a1)),
                    _mm512_loadu_ps(self.fraction.as_ptr().add(i)),
                ),
            );
            _mm512_mask_storeu_ps(self.weights.as_mut_ptr().add(i + 1), live, g);
        }
        // Even for the largest supported N each i32 lane accumulates at
        // most ceil(N/16)*16383. Widen before the horizontal reduction.
        if N > 131072 {
            let v: [i32; 16] = std::mem::transmute(upper);
            assert!(v.into_iter().map(i64::from).sum::<i64>() < i64::from(i32::MAX) - 1);
        }
        // B_i is symmetric about the center. Moving one step inward
        // converts lag k from one edge to two and loses lag length-k.
        let mut bias = 2 * c1[..length - 1]
            .iter()
            .zip(&c2[..length - 1])
            .map(|(&a, &b)| i64::from(a) + i64::from(b))
            .sum::<i64>();
        self.bias[self.start] = bias as f32;
        self.bias[self.end - 1] = bias as f32;
        for k in 1..=(length - 1) / 2 {
            let i = k - 1;
            let j = length - 1 - k;
            bias += i64::from(c0[i]) + i64::from(c3[i])
                - 2 * (i64::from(c1[i]) + i64::from(c2[i]) + i64::from(c1[j]) + i64::from(c2[j]));
            self.bias[self.start + k] = bias as f32;
            self.bias[self.end - 1 - k] = bias as f32;
        }
        _mm512_reduce_add_epi32(sum)
    }
    pub(super) unsafe fn predicted_keys(&mut self) {
        let step = _mm512_set1_epi32(16);
        let mut seq = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for i in (0..self.n).step_by(16) {
            let p = _mm512_mul_ps(
                _mm512_set1_ps(4.),
                _mm512_add_ps(
                    _mm512_loadu_ps(self.bias.as_ptr().add(i)),
                    _mm512_loadu_ps(self.guess.as_ptr().add(i)),
                ),
            );
            let high = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(p, _mm512_set1_ps(2147483648.));
            let q = _mm512_mask_mov_epi32(
                _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(p),
                high,
                _mm512_set1_epi32(i32::MAX),
            );
            let z = _mm512_xor_si512(q, _mm512_set1_epi32(i32::MIN));
            let a = _mm512_unpacklo_epi32(seq, z);
            let b = _mm512_unpackhi_epi32(seq, z);
            // In-lane unpack gives pairs of sites in each 128-bit lane.
            let lo = _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), b);
            let hi = _mm512_permutex2var_epi64(a, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), b);
            _mm512_storeu_si512(self.keys.as_mut_ptr().add(i).cast(), lo);
            _mm512_storeu_si512(self.keys.as_mut_ptr().add(i + 8).cast(), hi);
            seq = _mm512_add_epi32(seq, step);
        }
        self.keys[..self.start].fill(u64::MAX);
        self.keys[self.end..].fill(u64::MAX);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_prices_match_direct_including_boundary_bins() {
        const N: usize = 1152;
        let mut state = State {
            x: [0; 2 * MAX],
            rev: [0; 2 * MAX],
            c: [0; MAX],
            full: [0; MAX],
        };
        let rows: Vec<_> = (0..N / 64)
            .map(|b| {
                Group::pack(std::array::from_fn(|j| {
                    (mix((4096 * b + j + 123) as u64) & 16383) as u16
                }))
            })
            .collect();
        for (left, right) in [(0, 0), (63, 64), (0, 1), (53, 6), (9, 9)] {
            let len = N - left - right;
            for i in 0..N - 1 {
                let r = i % (2 * LEVELS - 9);
                let a = match i % 31 {
                    0 => LEVELS as i32 - 5,
                    1 => 5 - LEVELS as i32,
                    _ => r as i32 - (LEVELS as i32 - 5),
                };
                state.full[i] = a as i16;
            }
            let mut q = Projector::window(N, "plain", left, N - right);
            let total = unsafe { q.prepare::<N>(&state, &rows, 64) };
            let mut z = 0;
            let mut one = vec![0i64; N];
            let mut adj = one.clone();
            for i in 0..N - 1 {
                let k = i + 1;
                let price = |d: i32| {
                    rows[i / 64].values[(state.full[i] as i32 + d).unsigned_abs() as usize] as i32
                };
                z += price(0);
                let [a, b, c, d] = [4, 2, -2, -4].map(|d| price(d) - price(0));
                assert_eq!([a, b, c, d], q.costs.each_ref().map(|v| v[i] as i32));
                let p = 2 * (c - b);
                let r = d - a;
                let g = if 2 * k < len {
                    p as f32 + (r - p) as f32 * ((len - 2 * k) as f32 / (len - k) as f32)
                } else {
                    p as f32
                };
                assert_eq!(g.to_bits(), q.weights[k].to_bits());
                one[k] = one[i] + i64::from(2 * (b + c));
                adj[k] = adj[i] + i64::from(a + d - 4 * (b + c));
            }
            assert_eq!(z, total);
            for j in 0..len {
                let l = len - 1 - j;
                assert_eq!(q.bias[j + left], (one[j] + one[l] + adj[j.min(l)]) as f32);
                // Include midpoint rounding, extreme scores and ties.
                q.guess[left + j] = match j % 6 {
                    0 => -1e10,
                    1 => 1e10,
                    _ => 0.125 * (j % 7) as f32 - q.bias[left + j],
                };
            }
            unsafe {
                q.predicted_keys();
            }
            for j in 0..N {
                let rank = ((q.guess[j] + q.bias[j]) * 4.).round_ties_even() as i32;
                let expected = if (left..N - right).contains(&j) {
                    (((rank as u32 ^ 0x80000000) as u64) << 32) | j as u64
                } else {
                    u64::MAX
                };
                assert_eq!(q.keys[j], expected, "at {j}");
            }
        }
    }
}
