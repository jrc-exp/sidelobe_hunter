//! Native AVX-512 PSL experiments at 1024, 2048 and 4096.
//! Add --cfg extended_lengths for the 8192 block. Combine with
//! --cfg odd_windows for its odd neighbors. Use a larger worker stack.
//! Add --cfg wide_forecast with --cfg high_lags, --cfg extended_lengths,
//! --cfg odd_windows, --cfg rtx_model and the byte projection flags in
//! SIXTEEN.md to run the fixed-horizon beam at 16383, 16384 and 16385.
//! --cfg reuse_prefix with rtx_model reuses the common frontier of
//! modes 317 and 325..339 on one input. CSV tests count the budget for
//! each replay. Terminal throughput counts only actual expansions.
//! Add --cfg double_length to that build for 32767, 32768 and 32769.
//! Add --cfg long_64k on top of double_length for 65535, 65536 and 65537.
//! Add --cfg long_1m to long_256k for 524288, 1000000 and 1048576.
//! Forecast prices are supplied in tiles. Use RUST_MIN_STACK=1073741824.
//! With the full spectral build, --cfg long_256k adds 131072 and 262144
//! and their odd neighbors. Set RUST_MIN_STACK=268435456 for these jobs.
//! --cfg spectral with long_64k and reuse_prefix enables modes 370..375,
//! 377 and 380..399.
//! Use RUST_MIN_STACK=67108864 through N=65537.
//! build: see solvers/README.md for the full list of --cfg flags.
//! usage: long N T sweeps repeats threads seed modes starts.txt new.csv
//! Mode 0 is steepest self-avoiding search. Mode 1 takes the first
//! improvement with a random one- or two-site kick at a local minimum.
//! Mode 2 takes the steepest improvement with the same kick. Mode strings
//! are kind_power_parity_kick. Power 0 redraws from 2..=70 after a kick,
//! parity 0..10 controls the fraction of the one-unit parity correction.
//! Only the ranking function is quantized. PSL, peak counts and E are exact.
//! Add 4 to a mode to kick existing edits, 8 to optimize the window,
//! 16 to reject previously visited states in descent.
//! Power codes 101..106 redraw on a stall. 101,102 use 2..70 with
//! a kick every 2nd/5th stall. 103,104 use 4..24 with a kick every
//! 1st/3rd stall. 105,106 cycle through low, middle and high powers.
//! With --cfg pair_catch --cfg long_ball, add 32 for an exact two-flip
//! check when V<=64, 64 to include shifts and 128 to limit this to V<=16.
//! With --cfg top_pairs, add 256/512/768 for pairs among the best
//! 12/24/48 sites at stalls. Add a further 1024 to try them on all steps.
//! With --cfg chance, power codes 201..206 select lag-aware repair
//! probabilities. Use 201/202 for wide horizons, 203/204 for medium
//! horizons and 205/206 to interleave them with standard powers.
//! Codes 207..212 test longer horizons, shorter horizons, and cycles
//! from broad to local repair. See Mode::stall for the specific draws.
//! Codes 221..232 reuse the corresponding 201..212 schedule but model
//! flip locations with an empirical profile transferred from another N.
//! Add 2048 to the descent kind to use this profile for kicks as well.
//! Add --cfg overlap to the fringe beam build to enable 249..=251 for
//! starts with two equal ends. These modes use a quota on endpoint edits.
//! Mode 252 adds an optional one-step lookahead to fringe mode 239.
use std::arch::x86_64::*;
use std::{
    env, fs,
    io::{BufWriter, Write},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::Instant,
};

// --cfg odd_windows supports true odd lengths in a zero-filled SIMD block.
// --cfg horizon_control adds fixed short/long forecasts 253 and 254.
#[cfg(odd_windows)]
#[path = "long_odd.rs"]
mod odd;
#[cfg(all(wide_forecast, not(double_length)))]
const MAX: usize = 16512;
#[cfg(all(wide_forecast, double_length))]
const MAX: usize = if cfg!(long_1m) {
    1048704
} else if cfg!(long_256k) {
    262272
} else if cfg!(long_64k) {
    65664
} else {
    32896
};
#[cfg(all(extended_lengths, not(wide_forecast)))]
const MAX: usize = 8320;
#[cfg(all(not(extended_lengths), odd_windows))]
const MAX: usize = 4224;
#[cfg(not(any(odd_windows, extended_lengths)))]
const MAX: usize = 4096;
#[cfg(pair_catch)]
#[allow(dead_code)]
#[path = "cpu_saw_ball.rs"]
mod ball;
#[cfg(beam)]
#[path = "long_beam.rs"]
mod beam;
#[cfg(chance)]
#[path = "long_chance.rs"]
mod chance;
#[cfg(all(odd_windows, cycle))]
#[path = "long_cycle.rs"]
mod cycle;
#[cfg(joint)]
#[path = "long_joint.rs"]
mod joint;
#[cfg(any(sparse_cost, test))]
#[path = "long_rank.rs"]
mod long_rank;
#[cfg(overlap)]
#[path = "long_overlap.rs"]
mod overlap;
#[cfg(rtx_model)]
#[path = "long_rtx.rs"]
mod rtx;
#[cfg(teacher)]
#[path = "long_teacher.rs"]
mod teacher;
type Seq = [i8; MAX];

fn mix(mut a: u64) -> u64 {
    a = a.wrapping_add(0x9e3779b97f4a7c15);
    a = (a ^ (a >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    a = (a ^ (a >> 27)).wrapping_mul(0x94d049bb133111eb);
    a ^ (a >> 31)
}
struct Rng(u64);
impl Rng {
    fn pick(&mut self, n: usize) -> usize {
        self.0 = mix(self.0);
        ((self.0 as u128 * n as u128) >> 64) as usize
    }
}

fn parse(s: &str, n: usize) -> Seq {
    assert_eq!(s.len(), n / 4);
    let mut a = [0; MAX];
    for (i, v) in s.chars().enumerate() {
        let k = v.to_digit(16).unwrap();
        for j in 0..4 {
            a[4 * i + j] = if k & (8 >> j) != 0 { 1 } else { -1 };
        }
    }
    a
}
fn hex(a: &[i8]) -> String {
    a.chunks_exact(4)
        .map(|s| char::from_digit(s.iter().fold(0, |m, &v| 2 * m + (v > 0) as u32), 16).unwrap())
        .collect()
}

#[cfg(long_1m)]
#[path = "long_ntt.rs"]
mod long_ntt;
fn direct(x: &[i8]) -> Vec<i32> {
    #[cfg(long_1m)]
    if x.len() > 262272 {
        return long_ntt::lags(x);
    }
    (1..x.len())
        .map(|k| {
            x[..x.len() - k]
                .iter()
                .zip(&x[k..])
                .map(|(&a, &b)| (a * b) as i32)
                .sum()
        })
        .collect()
}

#[derive(Copy, Clone, Debug)]
struct Mode {
    kind: usize,
    power: usize,
    parity: usize,
    kick: usize,
}
impl Mode {
    fn parse(s: &str) -> Self {
        let [kind, power, parity, kick]: [usize; 4] = s
            .split('_')
            .map(|a| a.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        if matches!(power,374 | 375 | 377) {
            assert_eq!(kind,4224, "variable-width modes end at width 128");
        }
        if (380..400).contains(&power) {
            assert_eq!(parity, 0, "a late branch selects its own final horizon");
        }
        if matches!(power, 370..=375 | 377 | 380..=399) {
            assert!(
                cfg!(all(
                    spectral,
                    wide_forecast,
                    high_lags,
                    long_64k,
                    double_length,
                    rtx_model,
                    reuse_prefix
                )),
                "spectral modes require the full spectral build"
            );
        }
        #[cfg(rtx_model)]
        if matches!(power, 310..=318 | 325..=339 | 370..=375 | 377 | 380..=399) {
            assert!(kind > 4096 && matches!(kind - 4096, 8 | 16 | 32 | 64 | 128 | 256));
            assert!(parity < 3 && kick == 2);
            return Self {
                kind,
                power,
                parity,
                kick,
            };
        }
        #[cfg(beam)]
        if (2..=256).contains(&(kind & 4095))
            && (kind < 16384 || cfg!(shortlist) && kind >> 14 <= 5)
            && ((kind >> 12) & 3 == 1 || (cfg!(pair_catch) && matches!((kind >> 12) & 3, 2 | 3)))
        {
            assert!(
                ((201..=212).contains(&power)
                    || cfg!(joint) && (213..=216).contains(&power)
                    || cfg!(horizon_control) && matches!(power, 253 | 254)
                    || cfg!(fitted) && cfg!(joint) && (217..=220).contains(&power)
                    || cfg!(fringe)
                        && cfg!(joint)
                        && ((233..=240).contains(&power) || power == 252)
                        && kind & 8192 != 0
                    || cfg!(teacher)
                        && cfg!(fringe)
                        && cfg!(joint)
                        && (241..=248).contains(&power)
                        && kind & 8192 != 0
                    || cfg!(overlap)
                        && cfg!(fringe)
                        && cfg!(joint)
                        && (249..=251).contains(&power)
                        && parity == 5
                        && kind & 8192 != 0)
                    && parity <= 10
                    && kick <= 16
            );
            return Self {
                kind,
                power,
                parity,
                kick,
            };
        }
        assert!(
            (kind < 2048 || (cfg!(chance) && kind < 4096))
                && (kind & 255 < 32 || (cfg!(pair_catch) && kind & 32 != 0))
                && ((kind & 2047) < 256 || (cfg!(top_pairs) && kind & 768 != 0 && kind & 3 == 2))
                && kind & 3 <= 2
                && (power <= 106
                    || (cfg!(chance)
                        && ((201..=212).contains(&power) || (221..=232).contains(&power))))
                && parity <= 10
                && kick <= 16
        );
        Self {
            kind,
            power,
            parity,
            kick,
        }
    }
    fn stall(&self, count: usize, rng: &mut Rng) -> (usize, bool) {
        let code = if self.power >= 221 {
            self.power - 20
        } else {
            self.power
        };
        let power = match code {
            0 | 101 | 102 => 2 + rng.pick(69),
            103 | 104 => 4 + rng.pick(21),
            105 | 106 => match count % 3 {
                0 => 3 + rng.pick(6),
                1 => 9 + rng.pick(8),
                _ => 17 + rng.pick(30),
            },
            201 | 202 => 200 + rng.pick(12),
            203 | 204 => 202 + rng.pick(8),
            205 | 206 => {
                if count % 2 == 0 {
                    200 + rng.pick(11)
                } else {
                    4 + rng.pick(21)
                }
            }
            207 => 200 + rng.pick(16),
            208 => 200 + ((16 + rng.pick(10)) % 19),
            209 => 204 + rng.pick(12),
            210 => match count % 4 {
                0 => 209 + rng.pick(6),
                1 => 204 + rng.pick(5),
                2 => 200 + rng.pick(4),
                _ => 8 + rng.pick(15),
            },
            211 => {
                if count % 5 == 0 {
                    208 + rng.pick(6)
                } else {
                    200 + rng.pick(7)
                }
            }
            212 => {
                if count % 2 == 0 {
                    200 + ((16 + rng.pick(10)) % 19)
                } else {
                    4 + rng.pick(16)
                }
            }
            p => p,
        };
        let kick = match code {
            101 => count % 2 == 0,
            102 => count % 5 == 0,
            104 | 106 | 202 | 204 | 206 => count % 3 == 0,
            210 => count % 4 == 0,
            211 => count % 5 == 0,
            _ => true,
        };
        (power, kick)
    }
}

// Two permute-and-dot instructions per byte of the ranking table.
// 128 bins let us address |C'| exactly. Quantize relative to a moving
// ceiling instead of evaluating a^70 in an integer type.
struct Weights {
    lo: [__m512i; 2],
    hi: [__m512i; 2],
    #[cfg(any(sparse_cost, test))]
    values: [u16; 128],
    #[cfg(chance)]
    groups: Option<std::sync::Arc<[chance::Table]>>,
}
impl Weights {
    fn new(maxabs: i32, power: usize, t: i32, parity: usize) -> Self {
        let cap = (maxabs + 4) as f64;
        let values: [u16; 128] = std::array::from_fn(|a| {
            if a == 0 {
                return 0;
            }
            let adjusted = a as f64 + ((t ^ (a as i32)) & 1) as f64 * parity as f64 * 0.1;
            (65535.0 * (adjusted / cap).min(1.0).powi(power as i32)).round() as u16
        });
        unsafe {
            Self {
                lo: std::mem::transmute::<[u8; 128], [__m512i; 2]>(values.map(|v| v as u8)),
                hi: std::mem::transmute::<[u8; 128], [__m512i; 2]>(values.map(|v| (v >> 8) as u8)),
                #[cfg(any(sparse_cost, test))]
                values,
                #[cfg(chance)]
                groups: None,
            }
        }
    }
}

#[derive(Clone)]
struct State {
    x: [i8; 2 * MAX], // doubled signs, zero-padded on the right
    rev: [i8; 2 * MAX],
    c: Seq, // lag k is stored at k-1
    #[cfg(high_lags)]
    full: [i16; MAX],
}

type Quality = (i32, i32, i32, i64); // PSL, peak count, parity-adjusted excess and E

impl State {
    fn new<const N: usize>(signs: &Seq) -> Self {
        let mut s = Self {
            x: [0; 2 * MAX],
            rev: [0; 2 * MAX],
            c: [0; MAX],
            #[cfg(high_lags)]
            full: [0; MAX],
        };
        for (i, &a) in signs[..N].iter().enumerate() {
            s.x[i] = 2 * a;
            s.rev[N - 1 - i] = 2 * a;
        }
        for (i, a) in direct(&signs[..N]).into_iter().enumerate() {
            #[cfg(high_lags)]
            {
                s.full[i] =
                    i16::try_from(a).expect("starting correlation exceeds signed 16-bit range");
            }
            #[cfg(not(high_lags))]
            assert!(
                a.abs() <= 123,
                "correlation too large for byte path, lag {} = {a}",
                i + 1
            );
            s.c[i] = a as i8;
        }
        s
    }
    #[inline(always)]
    fn flip<const N: usize>(&mut self, i: usize) {
        assert!(i < N);
        let sign = self.x[i] / 2;
        for k in 0..N {
            let delta = sign * (self.x[i + 1 + k] + self.rev[N - i + k]);
            self.c[k] = self.c[k].wrapping_sub(delta);
            #[cfg(high_lags)]
            {
                self.full[k] -= delta as i16;
            }
        }
        self.x[i] *= -1;
        self.rev[N - i - 1] *= -1;
    }
    fn quality<const N: usize>(&self, t: i32) -> Quality {
        let mut e = 0;
        let mut top = 0;
        let mut v = 0;
        #[cfg(not(high_lags))]
        let lags = &self.c;
        #[cfg(high_lags)]
        let lags = &self.full;
        for &a in &lags[..N] {
            let x = (a as i32).abs();
            e += i64::from(x) * i64::from(x);
            top = top.max(x);
            v += (x + ((x ^ t) & 1) - t).max(0);
        }
        let count = lags[..N - 1]
            .iter()
            .map(|&x| ((x as i32).abs() == top) as i32)
            .sum();
        (top, count, v, e)
    }
    fn signs<const N: usize>(&self) -> Seq {
        let mut out = [0; MAX];
        for i in 0..N {
            out[i] = self.x[i] / 2;
        }
        out
    }

    // new[j] = old[j+dir] in the surviving window. Keep the incoming
    // sign free. Every positive lag loses and gains just one product.
    fn shift<const N: usize>(&self, dir: i32, z: i8, dst: &mut Self) {
        let a = if dir == 1 { &self.x } else { &self.rev };
        let b = if dir == 1 { &self.rev } else { &self.x };
        let dropped = a[0] / 2;
        for k in 0..N - 1 {
            let delta = (z * b[k] - dropped * a[k + 1]) / 2;
            dst.c[k] = self.c[k].wrapping_add(delta);
            #[cfg(high_lags)]
            {
                dst.full[k] = self.full[k] + delta as i16;
            }
        }
        let (x, r) = if dir == 1 {
            (&mut dst.x, &mut dst.rev)
        } else {
            (&mut dst.rev, &mut dst.x)
        };
        x[..N - 1].copy_from_slice(&a[1..N]);
        x[N - 1] = 2 * z;
        r[1..N].copy_from_slice(&b[..N - 1]);
        r[0] = 2 * z;
    }

    #[inline(always)]
    unsafe fn cost<const N: usize, const TRIAL: bool>(
        &self,
        i: usize,
        w: &Weights,
        cut: __m512i,
    ) -> (i32, bool) {
        let mut lo = _mm512_setzero_si512();
        let mut hi = lo;
        let mut mx = lo;
        // abs(C - sign * 2*(xL+xR)) = abs(sign*C - 2*(xL+xR)).
        let neg = 0u64.wrapping_sub((self.x[i] < 0) as u64);
        let one = _mm512_set1_epi8(1);
        for b in (0..N).step_by(64) {
            let read = |p: *const i8| _mm512_loadu_si512(p.add(b).cast());
            let c = read(self.c.as_ptr());
            let y = if TRIAL {
                let a = read(self.x.as_ptr().add(i + 1));
                let d = read(self.rev.as_ptr().add(N - i));
                let sum = _mm512_add_epi8(a, d);
                _mm512_mask_add_epi8(_mm512_sub_epi8(c, sum), neg, c, sum)
            } else {
                c
            };
            let a = _mm512_abs_epi8(y);
            mx = _mm512_max_epu8(mx, a);
            let lookup = |v: [__m512i; 2]| _mm512_permutex2var_epi8(v[0], a, v[1]);
            #[cfg(chance)]
            let (l, h) = if let Some(groups) = &w.groups {
                let tab = &groups[b / 64];
                (tab.lo, tab.hi)
            } else {
                (w.lo, w.hi)
            };
            #[cfg(not(chance))]
            let (l, h) = (w.lo, w.hi);
            lo = _mm512_dpbusd_epi32(lo, lookup(l), one);
            hi = _mm512_dpbusd_epi32(hi, lookup(h), one);
        }
        let v = _mm512_add_epi32(lo, _mm512_slli_epi32::<8>(hi));
        (
            _mm512_reduce_add_epi32(v),
            _mm512_cmpgt_epu8_mask(mx, cut) == 0,
        )
    }
}

#[cfg_attr(reuse_prefix, derive(Clone))]
struct Best {
    x: Seq,
    quality: Quality,
    step: usize,
    tests: usize,
    kicks: usize,
    phase: i32,
    checks: usize,
    nodes: u64,
    rescued: usize,
}
impl Best {
    fn offer<const N: usize>(&mut self, s: &State, q: Quality, step: usize, phase: i32) {
        if q < self.quality {
            self.quality = q;
            self.step = step;
            self.phase = phase;
            self.x = s.signs::<N>();
        }
    }
}

fn search<const N: usize>(
    original: &State,
    mode: Mode,
    t: i32,
    sweeps: usize,
    seed: u64,
    #[cfg(chance)] bank: &chance::Bank,
) -> Best {
    #[cfg(rtx_model)]
    if matches!(mode.power, 310..=318 | 325..=339 | 370..=375 | 377 | 380..=399) {
        return rtx::run::<N>(original, mode, t, sweeps, seed);
    }
    #[cfg(beam)]
    if mode.kind > 4096 {
        return beam::run::<N>(original, mode, t, sweeps, seed, bank);
    }
    let mut s = original.clone();
    let mut temp = original.clone();
    let mut phase = 0i32;
    let kind = mode.kind & 3;
    let undo = mode.kind & 4 != 0;
    let slides = mode.kind & 8 != 0;
    let forbid = kind == 0 || mode.kind & 16 != 0;
    let mut rng = Rng(seed);
    let mut seen = vec![0u64; 16384];
    let mut h = mix(seed);
    let mut q = s.quality::<N>(t);
    let mut best = Best {
        x: s.signs::<N>(),
        quality: q,
        step: 0,
        tests: 0,
        kicks: 0,
        phase: 0,
        checks: 0,
        nodes: 0,
        rescued: 0,
    };
    #[cfg(pair_catch)]
    let mut checked = std::collections::HashSet::<[u64; MAX / 64]>::new();
    let mut power = if mode.power == 0 || mode.power > 100 {
        24
    } else {
        mode.power
    };
    let mut stalls = 0;
    let mut offset = N - N / 4;
    let mut step = 0;
    #[cfg(top_pairs)]
    let n_pairs = [0, 12, 24, 48][(mode.kind >> 8) & 3];
    #[cfg(top_pairs)]
    let mut ranks = vec![(0i32, 0usize); N];
    #[cfg(sparse_cost)]
    let mut fast = long_rank::Scanner::new();
    while best.tests < N * sweeps {
        step += 1;
        if q.0 > 115 {
            break;
        }
        #[cfg(pair_catch)]
        if mode.kind & 32 != 0
            && best.quality.0 > t
            && q.0 <= t + 10
            && q.2 <= if mode.kind & 128 != 0 { 16 } else { 64 }
        {
            let mut key = [0u64; MAX / 64];
            for (b, a) in key[..N / 64].iter_mut().enumerate() {
                unsafe {
                    *a = _mm512_movepi8_mask(_mm512_loadu_si512(s.x.as_ptr().add(b * 64).cast()));
                }
            }
            if checked.insert(key) {
                best.checks += 1;
                let (hit, nodes) = ball::windows::rescue(
                    &s.signs::<N>()[..N],
                    &s.c,
                    t,
                    (mode.kind & 64 != 0) as i32,
                    2,
                );
                best.nodes += nodes;
                if let Some((d, _, y)) = hit {
                    let mut z = [0; MAX];
                    z[..N].copy_from_slice(&y);
                    let found = State::new::<N>(&z);
                    let quality = found.quality::<N>(t);
                    assert!(quality.0 <= t);
                    best.offer::<N>(&found, quality, step, phase + d);
                    best.rescued = step;
                }
            }
        }
        let table = Weights::new(q.0, if power >= 200 { 12 } else { power }, t, mode.parity);
        #[cfg(chance)]
        let table = if power >= 200 {
            let mut w = table;
            w.groups = Some(bank.get(
                power - 200,
                mode.parity + 11 * usize::from(mode.power >= 221),
            ));
            w
        } else {
            table
        };
        let cut = unsafe { _mm512_set1_epi8((best.quality.0 - 1) as i8) };
        let mut low = if kind == 0 {
            i32::MAX
        } else {
            unsafe { s.cost::<N, false>(0, &table, cut).0 }
        };
        let mut chosen = N;
        if forbid {
            seen[h as usize & 16383] = h;
        }
        if kind == 0 {
            offset = rng.pick(N);
        }
        #[cfg(sparse_cost)]
        let used_sparse = kind != 1
            && ((23..200).contains(&power) || (cfg!(chance_rows) && power >= 200))
            && unsafe { fast.scan::<N>(&s, &table, best.quality.0 - 1) };
        for j in 0..N {
            let i = (offset + j) & (N - 1);
            #[cfg(sparse_cost)]
            let (score, hit) = if used_sparse {
                (fast.cost[i], fast.hit[i / 64] >> (i % 64) & 1 != 0)
            } else {
                unsafe { s.cost::<N, true>(i, &table, cut) }
            };
            #[cfg(not(sparse_cost))]
            let (score, hit) = unsafe { s.cost::<N, true>(i, &table, cut) };
            #[cfg(top_pairs)]
            if n_pairs != 0 {
                ranks[i] = (score, i);
            }
            if hit {
                s.flip::<N>(i);
                best.offer::<N>(&s, s.quality::<N>(t), step, phase);
                s.flip::<N>(i);
            }
            if score < low {
                if forbid {
                    let hy = h ^ mix(i as u64);
                    if seen[hy as usize & 16383] == hy {
                        continue;
                    }
                }
                chosen = i;
                low = score;
                if kind == 1 {
                    best.tests += j + 1;
                    break;
                }
            }
        }
        if kind != 1 || chosen == N {
            best.tests += N;
        }
        let mut slide = None;
        if slides {
            for dir in [1, -1] {
                for z in [-1, 1] {
                    s.shift::<N>(dir, z, &mut temp);
                    let (score, hit) = unsafe { temp.cost::<N, false>(0, &table, cut) };
                    if hit {
                        best.offer::<N>(&temp, temp.quality::<N>(t), step, phase + dir);
                    }
                    if score >= low {
                        continue;
                    }
                    let mut hy = mix(seed);
                    if forbid {
                        for i in 0..N {
                            if temp.x[i] != original.x[i] {
                                hy ^= mix(i as u64);
                            }
                        }
                        if seen[hy as usize & 16383] == hy {
                            continue;
                        }
                    }
                    low = score;
                    slide = Some((dir, z, hy));
                }
            }
            best.tests += 4;
        }
        // Compare a two-sign edit using the *actual* neighbor state
        // after the first flip. This includes their mutual product.
        #[cfg(top_pairs)]
        if n_pairs != 0 && (mode.kind & 1024 != 0 || (chosen == N && slide.is_none())) {
            ranks.select_nth_unstable(n_pairs);
            let mut pair = None;
            for a in 0..n_pairs - 1 {
                let i = ranks[a].1;
                s.flip::<N>(i);
                for &(_, j) in &ranks[a + 1..n_pairs] {
                    let (score, hit) = unsafe { s.cost::<N, true>(j, &table, cut) };
                    if hit {
                        s.flip::<N>(j);
                        best.offer::<N>(&s, s.quality::<N>(t), step, phase);
                        s.flip::<N>(j);
                    }
                    if score < low {
                        let hy = h ^ mix(i as u64) ^ mix(j as u64);
                        if forbid && seen[hy as usize & 16383] == hy {
                            continue;
                        }
                        low = score;
                        pair = Some((i, j));
                    }
                }
                s.flip::<N>(i);
            }
            best.tests += n_pairs * (n_pairs - 1) / 2;
            if let Some((i, j)) = pair {
                slide = None;
                s.flip::<N>(i);
                h ^= mix(i as u64);
                chosen = j;
            }
        }
        #[cfg(long_trace)]
        let (old_power, old_q, old_phase) = (power, q, phase);
        if let Some((dir, z, hy)) = slide {
            s.shift::<N>(dir, z, &mut temp);
            std::mem::swap(&mut s, &mut temp);
            phase += dir;
            h = hy;
        } else if chosen < N {
            s.flip::<N>(chosen);
            h ^= mix(chosen as u64);
            offset = chosen;
        } else {
            if mode.power > 100 {
                let (p, perturb) = mode.stall(stalls, &mut rng);
                stalls += 1;
                power = p;
                if !perturb {
                    continue;
                }
            }
            let count = 1 + rng.pick(if mode.kick == 0 { 2 } else { mode.kick });
            best.kicks += 1;
            for _ in 0..count {
                if s.c[..N].iter().any(|x| x.unsigned_abs() > 123) {
                    break;
                }
                #[cfg(chance)]
                let mut i = if mode.kind & 2048 != 0 {
                    chance::draw(N, &mut rng)
                } else {
                    rng.pick(N)
                };
                #[cfg(not(chance))]
                let mut i = rng.pick(N);
                if undo {
                    let mut count = 0;
                    for j in 0..N {
                        let k = (j as i32 + phase) as usize;
                        if k < N && s.x[j] != original.x[k] {
                            count += 1;
                            if rng.pick(count) == 0 {
                                i = j;
                            }
                        }
                    }
                }
                s.flip::<N>(i);
                h ^= mix(i as u64);
            }
            if mode.power == 0 {
                power = 2 + rng.pick(69);
            }
        }
        q = s.quality::<N>(t);
        best.offer::<N>(&s, q, step, phase);
        #[cfg(long_trace)]
        {
            let dist = (0..N)
                .filter(|&j| {
                    let k = (j as i32 + phase) as usize;
                    k < N && s.x[j] != original.x[k]
                })
                .count();
            let action = if phase != old_phase {
                "slide"
            } else if chosen < N {
                "flip"
            } else {
                "kick"
            };
            println!("trace,{N},{seed},{step},{old_power},{power},{action},{chosen},{phase},{dist},{},{},{},{},{},{},{},{},{},{},{}",
                     old_q.0,old_q.1,old_q.2,q.0,q.1,q.2,q.3,best.quality.0,best.quality.1,best.quality.2,best.step);
        }
    }
    best
}
fn driver<const N: usize>(args: &[String]) {
    let t = args[2].parse::<i32>().unwrap();
    let sweeps = args[3].parse::<usize>().unwrap();
    let repeats = args[4].parse::<usize>().unwrap();
    let threads = args[5].parse::<usize>().unwrap();
    let base = args[6].parse::<u64>().unwrap();
    let modes: Vec<_> = args[7].split(',').map(|s| (s, Mode::parse(s))).collect();
    let n: usize = args[1].parse().unwrap();
    let offset = (N - n) / 2;
    if modes
        .iter()
        .any(|(_, m)| matches!(m.power, 370..=375 | 377 | 380..=399))
    {
        assert!(
            (1024..=MAX).contains(&N)
                && N % 128 == 0
                && ((N - 128).is_power_of_two() || N.next_power_of_two() <= MAX),
            "the 128-aligned block must fit the configured spectral transform"
        );
        assert!(is_x86_feature_detected!("avx512vl"));
    }
    #[cfg(high_lags)]
    assert!(
        modes.iter().all(|(_, m)| m.kind == 4128 && m.power == 201
            || cfg!(wide_forecast)
                && matches!(m.power, 310..=318 | 325..=339 | 370..=375 | 377 | 380..=399)),
        "high_lags needs mode 4128_201 or wide_forecast with a fixed-horizon profile"
    );
    if n > 65664 {
        assert!(
            cfg!(long_256k)
                && modes
                    .iter()
                    .all(|(_, m)| matches!(m.power, 370..=375 | 377 | 380..=399)),
            "long_256k expects the spectral family of forecasts"
        );
    }
    if n > 32896 {
        assert!(
            cfg!(long_64k)
                && modes
                    .iter()
                    .all(|(_, m)| matches!(m.power,310..=318 | 325..=339 | 370..=375 | 377 | 380..=399)),
            "long_64k requires a fixed-horizon profile"
        );
    }
    if n != N {
        assert!(cfg!(odd_windows) && cfg!(beam));
        assert!(
            modes.iter().all(|(_, m)| m.kind > 4096
                && m.kind & 8192 == 0
                && (matches!(m.power, 201..=216 | 253 | 254)
                    || cfg!(rtx_model)
                        && matches!(m.power, 310..=318 | 325..=339 | 370..=375 | 377 | 380..=399))),
            "odd windows require a beam without the even-window rescue"
        );
    }
    #[cfg(chance)]
    let bank = chance::Bank::new::<N>(t, &modes);
    let start = Instant::now();
    let rows: Vec<_> = fs::read_to_string(&args[8])
        .unwrap()
        .lines()
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .map(|line| {
            let (tag, h) = line.split_once(' ').unwrap();
            #[cfg(odd_windows)]
            let x = if N != n {
                odd::parse_window::<N>(h, n)
            } else {
                parse(h, N)
            };
            #[cfg(not(odd_windows))]
            let x = parse(h, N);
            (tag.to_string(), x, State::new::<N>(&x))
        })
        .collect();
    assert!(
        1 <= t
            && (t <= 100
                || (cfg!(all(wide_forecast, double_length))
                    && (t <= 210
                        || cfg!(long_256k) && n > 65664 && t <= 480
                        || cfg!(long_1m) && n > 262272 && t <= 910)
                    && modes.iter().all(
                        |(_, m)| matches!(m.power,310..=318 | 325..=339 | 370..=375 | 377 | 380..=399)
                    )))
            && sweeps > 0
            && repeats > 0
            && threads > 0
            && !rows.is_empty()
    );
    let mut file = BufWriter::new(fs::File::create_new(&args[9]).unwrap());
    writeln!(file,"n,target,start,mode,seed,trial,psl,peaks,v,e,d,step,tests,kicks,seconds,phase,hex,checks,nodes,rescued").unwrap();
    let work = AtomicUsize::new(0);
    let out = Mutex::new((file, (1000, 1000, 1000, i64::MAX), 0usize));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(||loop{
                let group=if cfg!(all(reuse_prefix,rtx_model)){modes.len()}else{1};
                let first=work.fetch_add(group,Ordering::Relaxed);
                let trial=first/(rows.len()*modes.len());
                if trial>=repeats {break;}
                let row=(first/modes.len())%rows.len();
                #[cfg(all(reuse_prefix,rtx_model))]
                let mut prefix=rtx::Prefix::default();
                for job in first..first+group{
                let (name,mode)=modes[job%modes.len()];
                let (tag,x,anchor)=&rows[row];
                let seed=base.wrapping_add((trial*rows.len()+row) as u64);
                let before=Instant::now();
                let ordinary=|| search::<N>(anchor,mode,t,sweeps,seed,
                    #[cfg(chance)] &bank);
                #[cfg(all(reuse_prefix,rtx_model))]
                let (best,credit)=if matches!(mode.power,370..=375 | 377 | 380..=399) || group>1 && matches!(mode.power,317 | 325..=339) {
                    let result=rtx::forecast::<N>(anchor,mode,t,sweeps,seed,Some(&mut prefix),tag);
                    (result,prefix.skipped*n)
                } else { (ordinary(),0) };
                #[cfg(not(all(reuse_prefix,rtx_model)))]
                let (best,credit)=(ordinary(),0);
                let elapsed=before.elapsed().as_secs_f64();
                let y=&best.x[offset..offset+n];
                let x=&x[offset..offset+n];
                let tests=if N==n {best.tests} else {
                    assert_eq!(best.tests%N,0);
                    best.tests/N*n
                };
                let dist=y.iter().zip(x).filter(|(a,b)|a!=b).count();
                let (psl,pk,v,e)=best.quality;
                let r=direct(y);
                assert_eq!(psl,r.iter().map(|z|z.abs()).max().unwrap());
                assert_eq!(pk,r.iter().filter(|z|z.abs()==psl).count() as i32);
                assert_eq!(e,r.iter().map(|&z|i64::from(z)*i64::from(z)).sum::<i64>());
                #[cfg(not(odd_windows))]
                let h=hex(y);
                #[cfg(odd_windows)]
                let h=odd::encode(y);
                let mut out=out.lock().unwrap();
                writeln!(out.0,"{n},{t},{tag},{name},{seed},{trial},{psl},{pk},{v},{e},{dist},{},{},{},{elapsed:.6},{},{h},{},{},{}",
                    best.step,tests,best.kicks,best.phase,best.checks,best.nodes,best.rescued).unwrap();
                out.2+=tests-credit;
                if best.quality<out.1{
                    out.1=best.quality;
                    println!("N={n} best={psl} pk={pk} v={v} e={e} d={dist} step={} start={tag} mode={name} seed={seed} {:.3}s",best.step,start.elapsed().as_secs_f64());
                    out.0.flush().unwrap();
                }
                }
            });
        }
    });
    let mut out = out.into_inner().unwrap();
    out.0.flush().unwrap();
    let wall = start.elapsed().as_secs_f64();
    println!(
        "N={n} finished jobs={} evals={} time={wall:.3} rate={:.2} M/s",
        repeats * rows.len() * modes.len(),
        out.2,
        out.2 as f64 / 1e6 / wall
    );
}

fn main() {
    // The main thread's default stack may not hold the largest vector state.
    #[cfg(long_64k)]
    std::thread::Builder::new()
        .stack_size(
            if cfg!(long_1m) {
                1024
            } else if cfg!(long_256k) {
                256
            } else {
                64
            } * 1024
                * 1024,
        )
        .spawn(dispatch)
        .unwrap()
        .join()
        .unwrap();
    #[cfg(not(long_64k))]
    dispatch();
}

fn dispatch() {
    assert!(
        is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("avx512vnni")
    );
    let args: Vec<_> = env::args().collect();
    #[cfg(all(spectral_audit, spectral, wide_forecast, long_64k, rtx_model))]
    if args.get(1).map(String::as_str) == Some("audit") {
        return rtx::audit::run(&args);
    }
    #[cfg(all(odd_windows, cycle))]
    if args.get(1).map(String::as_str) == Some("cycle") {
        return cycle::run(&args);
    }
    #[cfg(teacher)]
    if args.get(1).map(String::as_str) == Some("teacher") {
        return match args[2].as_str() {
            "1024" => teacher::main::<1024>(&args),
            "2048" => teacher::main::<2048>(&args),
            "4096" => teacher::main::<4096>(&args),
            _ => panic!("unexpected length"),
        };
    }
    assert_eq!(
        args.len(),
        10,
        "N T sweeps repeats threads seed modes starts.txt new.csv"
    );
    match &args[1][..] {
        "1024" => driver::<1024>(&args),
        "2048" => driver::<2048>(&args),
        "4096" => driver::<4096>(&args),
        #[cfg(extended_lengths)]
        "8192" => driver::<8192>(&args),
        #[cfg(wide_forecast)]
        "16384" => driver::<16384>(&args),
        #[cfg(all(wide_forecast, double_length))]
        "32768" => driver::<32768>(&args),
        #[cfg(all(wide_forecast, double_length, long_64k))]
        "65536" => driver::<65536>(&args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        "131072" => driver::<131072>(&args),
        #[cfg(all(long_256k, spectral, long_64k, wide_forecast, double_length))]
        "262144" => driver::<262144>(&args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        "524288" => driver::<524288>(&args),
        #[cfg(all(long_1m, long_256k, spectral, long_64k, wide_forecast, double_length))]
        "1048576" => driver::<1048576>(&args),
        #[cfg(all(
            long_1m,
            long_256k,
            spectral,
            long_64k,
            wide_forecast,
            double_length,
            odd_windows
        ))]
        "999999" | "1000000" | "1000001" => driver::<1_000_064>(&args),
        #[cfg(odd_windows)]
        other => odd::dispatch(other.parse().unwrap(), &args),
        #[cfg(not(odd_windows))]
        _ => panic!("unsupported length for this build"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_prices_and_updates() {
        let mut rng = Rng(777);
        for t in [5, 22, 31, 45] {
            let mut signs: Seq = [0; MAX];
            for x in &mut signs[..256] {
                *x = if rng.pick(2) == 0 { -1 } else { 1 };
            }
            let mut s = State::new::<256>(&signs);
            for m in 0..7 {
                let table = Weights::new(s.quality::<256>(t).0, 2 + 11 * m, t, m);
                for i in 0..256 {
                    let cut = unsafe { _mm512_set1_epi8(t as i8) };
                    let (cost, ok) = unsafe { s.cost::<256, true>(i, &table, cut) };
                    signs[i] *= -1;
                    let c = direct(&signs[..256]);
                    signs[i] *= -1;
                    assert_eq!(
                        cost,
                        c.iter()
                            .map(|x| table.values[x.unsigned_abs() as usize] as i32)
                            .sum::<i32>()
                    );
                    assert_eq!(ok, c.iter().all(|x| x.abs() <= t));
                }
                let i = rng.pick(256);
                s.flip::<256>(i);
                signs[i] *= -1;
                assert_eq!(s.signs::<256>(), signs);
                assert_eq!(s.c, State::new::<256>(&signs).c);
                for dir in [-1, 1] {
                    for z in [-1, 1] {
                        let mut y = signs;
                        if dir == 1 {
                            y.copy_within(1..256, 0);
                            y[255] = z;
                        } else {
                            y.copy_within(0..255, 1);
                            y[0] = z;
                        }
                        let mut dest = s.clone();
                        s.shift::<256>(dir, z, &mut dest);
                        assert_eq!(dest.signs::<256>(), y);
                        assert_eq!(dest.c, State::new::<256>(&y).c);
                    }
                }
            }
        }
    }
}
