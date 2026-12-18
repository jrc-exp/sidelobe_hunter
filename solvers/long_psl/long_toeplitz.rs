//! Symmetric Toeplitz product of length N using three complex transforms
//! of length N. Pack consecutive real samples into one complex sample.
//! Forward stages give bit-reversed spectra, inverse stages consume them.
use std::arch::x86_64::*;

pub(super) struct Transform {
    c: Vec<f32>,
    s: Vec<f32>,
    ar: Vec<f32>,
    ai: Vec<f32>,
    br: Vec<f32>,
    bi: Vec<f32>,
}

impl Transform {
    pub(super) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && (64..=1048576).contains(&n));
        let mut c = vec![0.; n + 64];
        let mut s = c.clone();
        let mut m = 1;
        while m < n {
            for j in 0..m {
                let (sn, cs) = (std::f64::consts::PI * j as f64 / m as f64).sin_cos();
                c[m + j] = cs as f32;
                s[m + j] = sn as f32;
            }
            if m < 16 {
                let off = n + m.trailing_zeros() as usize * 16;
                for j in 0..16 {
                    c[off + j] = c[m + j % m];
                    s[off + j] = s[m + j % m];
                }
            }
            m *= 2;
        }
        let ar = vec![0.; n];
        Self {
            c,
            s,
            ai: ar.clone(),
            br: ar.clone(),
            bi: ar.clone(),
            ar,
        }
    }

    // Four final DIF stages in registers (or first four DIT stages).
    // Each half receives the sum or rotated difference in its original slots.
    #[inline(always)]
    unsafe fn small<const INVERSE: bool, const M: i32>(
        r: &mut __m512,
        i: &mut __m512,
        c: __m512,
        s: __m512,
    ) {
        let mask = match M {
            8 => 0xff00,
            4 => 0xf0f0,
            2 => 0xcccc,
            1 => 0xaaaa,
            _ => unreachable!(),
        };
        let swap = |x| match M {
            8 => _mm512_shuffle_f32x4::<0x4e>(x, x),
            4 => _mm512_shuffle_f32x4::<0xb1>(x, x),
            2 => _mm512_permute_ps::<0x4e>(x),
            1 => _mm512_permute_ps::<0xb1>(x),
            _ => unreachable!(),
        };
        let (a, b) = (*r, *i);
        if INVERSE {
            let u = _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s));
            let v = _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, s));
            *r = _mm512_mask_sub_ps(_mm512_add_ps(a, swap(u)), mask, swap(a), u);
            *i = _mm512_mask_sub_ps(_mm512_add_ps(b, swap(v)), mask, swap(b), v);
        } else {
            let u = _mm512_sub_ps(swap(a), a);
            let v = _mm512_sub_ps(swap(b), b);
            *r = _mm512_mask_mov_ps(
                _mm512_add_ps(a, swap(a)),
                mask,
                _mm512_fmadd_ps(u, c, _mm512_mul_ps(v, s)),
            );
            *i = _mm512_mask_mov_ps(
                _mm512_add_ps(b, swap(b)),
                mask,
                _mm512_fmsub_ps(v, c, _mm512_mul_ps(u, s)),
            );
        }
    }

    #[inline(never)]
    unsafe fn fft<const INVERSE: bool>(re: &mut [f32], im: &mut [f32], c: &[f32], s: &[f32]) {
        let n = re.len();
        assert!(im.len() == n && c.len() >= n + 64 && s.len() >= n + 64);
        let x = re.as_mut_ptr();
        let y = im.as_mut_ptr();
        let tail = || {
            let cf = |j: usize| _mm512_loadu_ps(c.as_ptr().add(n + j * 16));
            let sf = |j: usize| _mm512_loadu_ps(s.as_ptr().add(n + j * 16));
            for a in (0..n).step_by(16) {
                let mut u = _mm512_loadu_ps(x.add(a));
                let mut v = _mm512_loadu_ps(y.add(a));
                if INVERSE {
                    Self::small::<true, 1>(&mut u, &mut v, cf(0), sf(0));
                    Self::small::<true, 2>(&mut u, &mut v, cf(1), sf(1));
                    Self::small::<true, 4>(&mut u, &mut v, cf(2), sf(2));
                    Self::small::<true, 8>(&mut u, &mut v, cf(3), sf(3));
                } else {
                    Self::small::<false, 8>(&mut u, &mut v, cf(3), sf(3));
                    Self::small::<false, 4>(&mut u, &mut v, cf(2), sf(2));
                    Self::small::<false, 2>(&mut u, &mut v, cf(1), sf(1));
                    Self::small::<false, 1>(&mut u, &mut v, cf(0), sf(0));
                }
                _mm512_storeu_ps(x.add(a), u);
                _mm512_storeu_ps(y.add(a), v);
            }
        };
        if INVERSE {
            tail();
        }
        let mut m = if INVERSE { 16 } else { n / 2 };
        while m >= 16 && m < n {
            for a in (0..n).step_by(2 * m) {
                for j in (0..m).step_by(16) {
                    let u = _mm512_loadu_ps(c.as_ptr().add(m + j));
                    let v = _mm512_loadu_ps(s.as_ptr().add(m + j));
                    let k = a + j;
                    let p = _mm512_loadu_ps(x.add(k));
                    let q = _mm512_loadu_ps(y.add(k));
                    let r = _mm512_loadu_ps(x.add(k + m));
                    let t = _mm512_loadu_ps(y.add(k + m));
                    let (lo0, lo1, hi0, hi1) = if INVERSE {
                        let g = _mm512_fmsub_ps(r, u, _mm512_mul_ps(t, v));
                        let h = _mm512_fmadd_ps(t, u, _mm512_mul_ps(r, v));
                        (
                            _mm512_add_ps(p, g),
                            _mm512_add_ps(q, h),
                            _mm512_sub_ps(p, g),
                            _mm512_sub_ps(q, h),
                        )
                    } else {
                        let g = _mm512_sub_ps(p, r);
                        let h = _mm512_sub_ps(q, t);
                        (
                            _mm512_add_ps(p, r),
                            _mm512_add_ps(q, t),
                            _mm512_fmadd_ps(g, u, _mm512_mul_ps(h, v)),
                            _mm512_fmsub_ps(h, u, _mm512_mul_ps(g, v)),
                        )
                    };
                    _mm512_storeu_ps(x.add(k), lo0);
                    _mm512_storeu_ps(y.add(k), lo1);
                    _mm512_storeu_ps(x.add(k + m), hi0);
                    _mm512_storeu_ps(y.add(k + m), hi1);
                }
            }
            if INVERSE {
                m *= 2;
            } else {
                m /= 2;
            }
        }
        if !INVERSE {
            tail();
        }
    }

    // For real, even h of length 2N, pack the even samples in the real
    // part and the odd samples in the imaginary part. If A is the DFT
    // of packed x and B of packed h, the DFT of the packed convolution is
    // Re(B[k]) A[k] + i Im(B[k]) conj(A[-k]). In bit-reversed order
    // the partner -k reverses each block [2^j,2^(j+1)).
    pub(super) unsafe fn apply(&mut self, twice_x: &[i8], g: &[f32], out: &mut [f32]) {
        let n = self.ar.len();
        let m = n / 2;
        let count = g.len();
        assert!(matches!(count.checked_sub(n), Some(0 | 128)) && count < 2 * n);
        assert!(twice_x.len() >= count && out.len() >= count && g[0] == 0.);
        for j in 0..m {
            self.ar[j] = twice_x[2 * j] as f32;
            self.ai[j] = twice_x[2 * j + 1] as f32;
            self.br[j] = g[2 * j];
            self.bi[j] = g[2 * j + 1];
            self.br[m + j] = if j == 0 { 0. } else { g[n - 2 * j] };
            self.bi[m + j] = g[n - 1 - 2 * j];
        }
        self.ar[m..].fill(0.);
        self.ai[m..].fill(0.);
        // The circular embedding is length 2n. A window slightly longer
        // than n still fits. Put the extra samples in its second half.
        if count > n {
            self.br[m] = g[n];
            for j in m..count / 2 {
                self.ar[j] = twice_x[2 * j] as f32;
                self.ai[j] = twice_x[2 * j + 1] as f32;
            }
        }
        Self::fft::<false>(&mut self.ar, &mut self.ai, &self.c, &self.s);
        Self::fft::<false>(&mut self.br, &mut self.bi, &self.c, &self.s);
        let mut base = 0usize;
        while base < n {
            let len = base.max(1);
            for a in 0..len {
                let i = base + a;
                let j = base + len - 1 - a;
                let real = self.ar[i] * self.br[i] + self.ai[j] * self.bi[i];
                let imag = self.ai[i] * self.br[i] + self.ar[j] * self.bi[i];
                self.br[i] = real;
                self.bi[i] = imag;
            }
            base += len;
        }
        Self::fft::<true>(&mut self.br, &mut self.bi, &self.c, &self.s);
        let scale = 0.25 / n as f32;
        for j in 0..count / 2 {
            out[2 * j] = self.br[j] * scale * twice_x[2 * j] as f32;
            out[2 * j + 1] = self.bi[j] * scale * twice_x[2 * j + 1] as f32;
        }
        // Only the two small corner triangles see circular aliasing.
        // Each endpoint pair at distance d > n saw weight g[2n-d].
        // Correct both contributions in at most 128*127/2 pair visits.
        for d in n + 1..count {
            let adjust = (g[d] - g[2 * n - d]) * 0.25;
            if adjust != 0. {
                for i in 0..count - d {
                    let delta = adjust * twice_x[i] as f32 * twice_x[i + d] as f32;
                    out[i] += delta;
                    out[i + d] += delta;
                }
            }
        }
    }
}
