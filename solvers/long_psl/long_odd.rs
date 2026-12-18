//! Long odd windows share the vectorized beam with the powers of two.
//! Non-sign lanes are zero throughout. Lock those sites before the first
//! extension. Ranking tables still use the block length as an approximation.
//! PSL, energy, edit distance and candidate counts use the true length.
use super::*;

pub(super) fn parse_window<const N: usize>(s: &str, n: usize) -> Seq {
    assert!(n <= N && N <= MAX && s.len() == n.div_ceil(4));
    let mut x = [0; MAX];
    let start = (N - n) / 2;
    for (i, v) in s.chars().rev().enumerate() {
        let digit = v.to_digit(16).unwrap();
        for j in 0..4 {
            let bit = 4 * i + j;
            let on = digit >> j & 1 != 0;
            if bit < n {
                x[start + n - 1 - bit] = if on { 1 } else { -1 };
            } else {
                assert!(!on, "nonzero leading hex pad");
            }
        }
    }
    x
}
pub(super) fn encode(y: &[i8]) -> String {
    assert!(y.iter().all(|a| a.abs() == 1));
    let mut padded = vec![0; (4 - y.len() % 4) % 4];
    padded.extend_from_slice(y);
    hex(&padded)
}
pub(super) fn dispatch(n: usize, args: &[String]) {
    assert!(n % 2 == 1);
    match n {
        897..=1023 => driver::<1024>(args),
        1025..=1151 => driver::<1152>(args),
        1921..=2047 => driver::<2048>(args),
        2049..=2175 => driver::<2176>(args),
        3969..=4095 => driver::<4096>(args),
        4097..=4223 => driver::<4224>(args),
        #[cfg(extended_lengths)]
        8065..=8191 => driver::<8192>(args),
        #[cfg(extended_lengths)]
        8193..=8319 => driver::<8320>(args),
        #[cfg(wide_forecast)]
        16257..=16383 => driver::<16384>(args),
        #[cfg(wide_forecast)]
        16385..=16511 => driver::<16512>(args),
        #[cfg(all(wide_forecast, double_length))]
        32641..=32767 => driver::<32768>(args),
        #[cfg(all(wide_forecast, double_length))]
        32769..=32895 => driver::<32896>(args),
        #[cfg(all(wide_forecast, double_length, long_64k))]
        65409..=65535 => driver::<65536>(args),
        #[cfg(all(wide_forecast, double_length, long_64k))]
        65537..=65663 => driver::<65664>(args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        130945..=131071 => driver::<131072>(args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        131073..=131199 => driver::<131200>(args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        262017..=262143 => driver::<262144>(args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        262145..=262271 => driver::<262272>(args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        524161..=524287 => driver::<524288>(args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        524289..=524415 => driver::<524416>(args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        1048449..=1048575 => driver::<1048576>(args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        1048577..=1048703 => driver::<1048704>(args),
        _ => panic!("unsupported odd length for this build"),
    }
}
// A sensitivity control truncates the prime period before rotation.
// Its initial peak can exceed 127. Keep every lag in i16 and extend the
// price model's absorbing upper boundary with the maximum u16 penalty.
// The score is only a ranking, so compare actual i16 values to the cap.
#[cfg(high_lags)]
pub(super) unsafe fn wide_scan<const N: usize>(
    s: &State,
    w: &Weights,
    cap: i32,
    scan: &mut long_rank::Scanner,
) {
    let tables = w.groups.as_ref().unwrap();
    let bound = _mm512_set1_epi16(cap as i16);
    let one = _mm512_set1_epi8(1);
    scan.hit.fill(0);
    for i in 0..N {
        let neg = if s.x[i] < 0 { u32::MAX } else { 0 };
        let mut lo = _mm512_setzero_si512();
        let mut hi = lo;
        let mut bad = 0;
        for b in (0..N).step_by(64) {
            let mut part = [_mm256_setzero_si256(); 2];
            for q in 0..2 {
                let j = b + q * 32;
                let c = _mm512_loadu_si512(s.full.as_ptr().add(j).cast());
                let a = _mm256_loadu_si256(s.x.as_ptr().add(i + 1 + j).cast());
                let d = _mm256_loadu_si256(s.rev.as_ptr().add(N - i + j).cast());
                let u = _mm512_cvtepi8_epi16(_mm256_add_epi8(a, d));
                let y = _mm512_abs_epi16(_mm512_mask_add_epi16(_mm512_sub_epi16(c, u), neg, c, u));
                bad |= _mm512_cmpgt_epi16_mask(y, bound);
                part[q] = _mm512_cvtusepi16_epi8(y);
            }
            let a = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(part[0]), part[1]);
            let overflow = _mm512_movepi8_mask(a);
            let price = |q: [__m512i; 2]| {
                _mm512_mask_mov_epi8(
                    _mm512_permutex2var_epi8(q[0], a, q[1]),
                    overflow,
                    _mm512_set1_epi8(-1),
                )
            };
            lo = _mm512_dpbusd_epi32(lo, price(tables[b / 64].lo), one);
            hi = _mm512_dpbusd_epi32(hi, price(tables[b / 64].hi), one);
        }
        scan.cost[i] = _mm512_reduce_add_epi32(lo) + 256 * _mm512_reduce_add_epi32(hi);
        if bad == 0 {
            scan.hit[i / 64] |= 1 << (i % 64);
        }
    }
}

#[cfg(all(test, high_lags))]
#[test]
fn high_lag_prices() {
    const N: usize = 256;
    let mode = Mode::parse("4128_201_5_2");
    let bank = chance::Bank::new::<N>(21, &[("4128_201_5_2", mode)]);
    let mut table = Weights::new(25, 12, 21, 5);
    table.groups = Some(bank.get(5, 5));
    let mut x = [0; MAX];
    x[2..253].fill(1);
    x[44] = -1;
    let s = State::new::<N>(&x);
    let mut scan = long_rank::Scanner::new();
    let cap = s.quality::<N>(21).0 - 1;
    unsafe {
        wide_scan::<N>(&s, &table, cap, &mut scan);
    }
    for i in 2..253 {
        let mut a = s.clone();
        a.flip::<N>(i);
        let mut sum = 0;
        for (j, &c) in a.full[..N].iter().enumerate() {
            let d = c.unsigned_abs() as usize;
            sum += if d >= 128 {
                65535
            } else {
                table.groups.as_ref().unwrap()[j / 64].values[d] as i32
            };
        }
        assert_eq!(sum, scan.cost[i]);
        assert_eq!(
            a.quality::<N>(21).0 <= cap,
            scan.hit[i / 64] >> (i % 64) & 1 != 0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_is_inert() {
        for n in [129, 131, 189, 253, 255] {
            let mut x: Vec<i8> = (0..n)
                .map(|i| if mix(i as u64) & 1 == 0 { 1 } else { -1 })
                .collect();
            let text = encode(&x);
            assert_eq!(text.len(), (n + 3) / 4);
            let raw = parse_window::<256>(&text, n);
            let off = (256 - n) / 2;
            assert_eq!(&raw[off..off + n], x);
            let mut state = State::new::<256>(&raw);
            for i in [0, n - 1, n / 2, 4, n - 3] {
                state.flip::<256>(off + i);
                x[i] *= -1;
                let y = state.signs::<256>();
                assert_eq!(&y[off..off + n], x);
                assert!(y[..off].iter().chain(&y[off + n..]).all(|&a| a == 0));
                let c = direct(&x);
                assert!(c.iter().zip(&state.c).all(|(&a, &b)| a == b as i32));
                assert!(state.c[n - 1..].iter().all(|&a| a == 0));
                let q = state.quality::<256>(20);
                assert_eq!(q.0, c.iter().copied().map(i32::abs).max().unwrap());
                assert_eq!(q.3, c.iter().map(|&v| i64::from(v) * i64::from(v)).sum());
            }
        }
    }
    #[test]
    #[should_panic(expected = "nonzero leading hex pad")]
    fn rejects_extra_bits() {
        parse_window::<128>("ff", 5);
    }
}
