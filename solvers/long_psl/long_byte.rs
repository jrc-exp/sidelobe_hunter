//! AVX-512 byte-domain projection of a lag row onto all flip positions.
//! Each padded symbol is 0/1/2 for -1/absent/+1. The two neighbors sum
//! to a shuffle index in 0..=4, reflected at 2 for a negative center.
//! This computes the same u16 prices as the word and dense scans. Split
//! into runs whose u16 sums cannot overflow, then widen those sums.

use super::*;

struct Row {
    k: usize,
    lo: [u8; 16],
    hi: [u8; 16],
}

struct Lines {
    rows: Vec<Row>,
    cuts: Vec<usize>,
    span: u32,
}

impl Lines {
    fn new() -> Self {
        Self {
            rows: Vec::with_capacity(MAX / 2),
            cuts: Vec::new(),
            span: 0,
        }
    }
    fn clear(&mut self) {
        self.rows.clear();
        self.cuts.clear();
        self.span = 0;
    }
    #[inline(always)]
    fn push(&mut self, line: Row, bound: u32) {
        if self.span + bound > u16::MAX as u32 {
            self.cuts.push(self.rows.len());
            self.span = 0;
        }
        self.span += bound;
        self.rows.push(line);
    }
}

pub(super) struct Bytes {
    signs: [u8; 3 * MAX],
    narrow: Lines,
    wide: Lines,
}

impl Bytes {
    pub(super) fn new() -> Self {
        Self {
            signs: [1; 3 * MAX],
            narrow: Lines::new(),
            wide: Lines::new(),
        }
    }
    pub(super) fn len(&self) -> usize {
        self.narrow.rows.len() + self.wide.rows.len()
    }
    pub(super) fn clear(&mut self) {
        self.narrow.clear();
        self.wide.clear();
    }
    #[inline(always)]
    pub(super) fn push(&mut self, k: usize, u: i32, w: [u16; 8]) {
        let a = if u == 1 {
            [0, w[7], w[0], w[1], 0]
        } else {
            [w[6], w[7], w[0], w[1], w[2]]
        };
        let bound = *a.iter().max().unwrap() as u32;
        let mut line = Row {
            k,
            lo: [0; 16],
            hi: [0; 16],
        };
        for i in 0..5 {
            line.lo[i] = a[i] as u8;
            line.hi[i] = (a[i] >> 8) as u8;
        }
        if bound <= 255 {
            self.narrow.push(line, bound);
        } else {
            self.wide.push(line, bound);
        }
    }
    #[inline(always)]
    unsafe fn accumulate<const WIDE: bool, const LANES: usize>(
        lines: &Lines,
        ptr: *const u8,
        neg: &[u64; LANES],
        total: &mut [[__m512i; 4]; LANES],
    ) {
        let mut start = 0;
        let zero = _mm512_setzero_si512();
        let four = _mm512_set1_epi8(4);
        for &end in lines.cuts.iter().chain(std::iter::once(&lines.rows.len())) {
            let mut partial = [[zero; 2]; LANES];
            for row in &lines.rows[start..end] {
                let lo = _mm512_broadcast_i32x4(_mm_loadu_si128(row.lo.as_ptr().cast()));
                let hi = if WIDE {
                    _mm512_broadcast_i32x4(_mm_loadu_si128(row.hi.as_ptr().cast()))
                } else {
                    zero
                };
                for i in 0..LANES {
                    let p = ptr.add(i * 64);
                    let a = _mm512_loadu_si512(p.sub(row.k).cast());
                    let b = _mm512_loadu_si512(p.add(row.k).cast());
                    let q = _mm512_add_epi8(a, b);
                    let index = _mm512_mask_sub_epi8(q, neg[i], four, q);
                    let l = _mm512_shuffle_epi8(lo, index);
                    let h = if WIDE {
                        _mm512_shuffle_epi8(hi, index)
                    } else {
                        zero
                    };
                    partial[i][0] = _mm512_add_epi16(partial[i][0], _mm512_unpacklo_epi8(l, h));
                    partial[i][1] = _mm512_add_epi16(partial[i][1], _mm512_unpackhi_epi8(l, h));
                }
            }
            for i in 0..LANES {
                for j in 0..2 {
                    let a = partial[i][j];
                    total[i][2 * j] =
                        _mm512_add_epi32(total[i][2 * j], _mm512_unpacklo_epi16(a, zero));
                    total[i][2 * j + 1] =
                        _mm512_add_epi32(total[i][2 * j + 1], _mm512_unpackhi_epi16(a, zero));
                }
            }
            start = end;
        }
    }

    pub(super) unsafe fn scan<const N: usize, const LANES: usize>(
        &mut self,
        s: &State,
        baseline: i32,
        cost: &mut [i32; MAX],
    ) {
        assert!(N <= MAX && N % (64 * LANES) == 0);
        for i in 0..N {
            self.signs[MAX + i] = (1 + s.x[i] / 2) as u8;
        }
        for base in (0..N).step_by(64 * LANES) {
            let ptr = self.signs.as_ptr().add(MAX + base);
            let neg: [u64; LANES] = std::array::from_fn(|i| {
                _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(ptr.add(i * 64).cast()),
                    _mm512_setzero_si512(),
                )
            });
            let mut sum = [[_mm512_set1_epi32(baseline); 4]; LANES];
            Self::accumulate::<false, LANES>(&self.narrow, ptr, &neg, &mut sum);
            Self::accumulate::<true, LANES>(&self.wide, ptr, &neg, &mut sum);
            // Unpack grouped 4-site lanes back to contiguous site order.
            for (i, [a, b, c, d]) in sum.into_iter().enumerate() {
                let x = _mm512_shuffle_i32x4::<0x44>(a, b);
                let y = _mm512_shuffle_i32x4::<0x44>(c, d);
                let z = _mm512_shuffle_i32x4::<0xee>(a, b);
                let w = _mm512_shuffle_i32x4::<0xee>(c, d);
                let dst = cost.as_mut_ptr().add(base + 64 * i);
                _mm512_storeu_si512(dst.cast(), _mm512_shuffle_i32x4::<0x88>(x, y));
                _mm512_storeu_si512(dst.add(16).cast(), _mm512_shuffle_i32x4::<0xdd>(x, y));
                _mm512_storeu_si512(dst.add(32).cast(), _mm512_shuffle_i32x4::<0x88>(z, w));
                _mm512_storeu_si512(dst.add(48).cast(), _mm512_shuffle_i32x4::<0xdd>(z, w));
            }
        }
    }
}
