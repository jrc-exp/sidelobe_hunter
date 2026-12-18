//! Native AVX-512 model for the structured GPU pilot. Mode 310, 311 and
//! 312 select pilot, full and relaxed. Modes 313/314 are sensitivity tests.
//! Mode 317 uses weight 0.4 and ranks all four children together.
//! Modes 315 (four), 316 (weight) and 318 (both, clipped) isolate changes.
//! In modes 325..=339, start as 317 then reduce the weight of a
//! forecast ending at T+1 for the last 1, 2, 4, 8 or 12 future steps.
//! The terminal score at zero remaining steps is unchanged.
//! Mode 370 raises precision at h>=8. Modes 371/372/373 project it
//! onto a symmetric convolution and rerank 64/32/16 sites exactly.
//! Modes 374/375/377 use 371's prices, opening with a narrower beam.
//! Modes 380..399 reuse the fine 64-site projection up to D-25.
//! Choose a terminal weight by the last digit modulo 5 (0.4, 0,
//! 0.06, 0.17, 0.75). Groups of five use the original fine-price
//! schedule, finer prices throughout, then that same fine precision
//! with 70% or 140% of the final horizon.
//! The third field selects 100%, 75%, 125% of the remaining depth
//! outside these branches. For 380..399 set it to zero.
//! For a search starting from an inherited correction set, use the
//! normal build to allow reversals. The optional --cfg lock_prefix
//! comparison locks the sites after '~' in a prime-window input tag.
//! The bitset implementation checks complete edit sets for equality.
//! The default build checks headroom before each byte-sized lag update.
//! --cfg wide_forecast uses signed 16-bit lags with 256 price levels.
//! --cfg long_64k extends this to 384 levels with wider site keys.

use super::*;
use std::sync::{Arc, OnceLock};
#[cfg(all(spectral_audit, spectral, wide_forecast, long_64k))]
#[path = "long_spectral_audit.rs"]
pub(super) mod audit;
#[cfg(all(spectral, wide_forecast))]
#[path = "long_spectral.rs"]
mod spectral;
#[inline]
fn next_width(power: usize, width: usize, layer: usize, depth: usize, parents: usize) -> usize {
    // Width hypotheses use a nominal 128, which also sets the input budget.
    // After the first layer give a newly widened beam at most two slots per parent.
    let desired = match power {
        374 if (layer - 1) * 4 < depth => 8,
        375 if (layer - 1) * 2 < depth => 16,
        377 => 16 << ((layer - 1) * 4 / depth),
        374 | 375 => width,
        _ => return width,
    };
    if layer == 1 {
        desired
    } else {
        desired.min(2 * parents)
    }
}

#[cfg(test)]
#[test]
fn verify_growth_budget() {
    for (mode, expected) in [
        (371, 341852160),
        (374, 256786432),
        (375, 188760064),
        (377, 159137792),
    ] {
        let mut parents = 1;
        let mut count = 0;
        for layer in 1..=164 {
            count += parents;
            parents = next_width(mode, 128, layer, 164, parents);
        }
        assert_eq!(count * 16384, expected);
        assert_eq!(parents, 128);
    }
}

// The maximum number of modeled future steps depends on the length.
fn horizon(n: usize) -> usize {
    if n > 524416 {
        11776
    } else if n > 262272 {
        5888
    } else if n > 131200 {
        2944
    } else if n > 65664 {
        1472
    } else if n > 32896 {
        736
    } else if n > 16512 {
        448
    } else if n > 8320 {
        224
    } else if n > 4096 {
        112
    } else {
        64
    }
}
#[cfg(not(wide_forecast))]
use chance::Table as Group;
#[cfg(wide_forecast)]
use long_rank::wide::Group;
#[cfg(wide_forecast)]
const LEVELS: usize = long_rank::wide::BINS;
#[cfg(not(wide_forecast))]
const LEVELS: usize = 128;
// Above 32,896 sites reserve a full 32 bits for cost. Preserve previous
// saturation and tie ordering on smaller blocks for exact replay.
#[cfg(long_64k)]
type RankKey = u64;
#[cfg(not(long_64k))]
type RankKey = u32;
struct Rtable {
    q: Vec<Arc<[Group]>>,
}
type Cache = std::collections::HashMap<(usize, i32, usize), Arc<Rtable>>;
static TAB: OnceLock<Mutex<Cache>> = OnceLock::new();
#[cfg(all(long_1m, wide_forecast, long_256k))]
#[path = "long_stream.rs"]
mod stream;
#[inline]
fn price(v: usize, j: usize, h: usize, t: i32, t0: i32, k: usize, n: usize, prob: f64) -> u16 {
    if h == 0 {
        return if j as i32 <= t {
            0
        } else if j as i32 == t + 1 {
            1
        } else {
            127
        };
    }
    let price = -24. * prob.max(1e-160).ln();
    let excess = (j as i32 - t0 - 2 * (1 + i32::from(k < n / 2)) * h as i32).max(0) as u16;
    if matches!(v, 310 | 314 | 318) {
        price.round_ties_even().min(127.) as u16
    } else if excess > 0 && prob < 1e-120 {
        (9000 + excess.min(74) * 100).min(16383)
    } else {
        if v == 370 && h >= 8 || (380..390).contains(&v) && (h >= 8 || v >= 385) {
            (price * 32.).round_ties_even().min(16383.) as u16
        } else {
            price.round_ties_even() as u16
        }
    }
}
#[cfg(any(test, spectral_audit))]
fn init<const N: usize>(t: i32, v: usize) -> Rtable {
    truncated::<N>(t, v, usize::MAX)
}

fn truncated<const N: usize>(t: i32, v: usize, requested: usize) -> Rtable {
    let t0 = t + if matches!(v, 312 | 314) { 1 } else { 0 };
    // Coarse branches need 12 * 1.25 and fine branches up to 24 * 1.4 edits.
    // Avoid building the hundreds of earlier layers for each new weight.
    let last = if (380..390).contains(&v) {
        36
    } else if matches!(v, 325 | 330 | 335) {
        15
    } else {
        horizon(N)
    };
    let last = last.min(requested);
    // Limit memory at 2^17 and 2^18. This coarsens only the
    // probability model. All correlations are updated individually.
    #[cfg(wide_forecast)]
    let band = long_rank::wide::stride(N);
    #[cfg(not(wide_forecast))]
    let band = 64;
    let mut rows: Vec<_> = (0..=last)
        .map(|_| Vec::with_capacity(N.div_ceil(band)))
        .collect();
    for left in (0..N).step_by(band) {
        let k = left + band.min(N - left) / 2;
        let laws: [_; LEVELS] = std::array::from_fn(|c| chance::law(N, k, c, false));
        let soft = match v {
            313 => 0.9,
            316..=318 | 370 => 0.4,
            380..=389 => [0.4, 0., 0.06, 0.17, 0.75][v % 5],
            325 => 0.,
            330 => 0.06,
            335 => 0.17,
            _ => 0.25,
        };
        let mut f: [f64; LEVELS] = std::array::from_fn(|c| {
            if c as i32 <= t0 {
                1.
            } else if c as i32 == t0 + 1 {
                soft
            } else {
                0.
            }
        });
        for (h, row) in rows.iter_mut().enumerate() {
            let q = std::array::from_fn(|j| price(v, j, h, t, t0, k, N, f[j]));
            row.push(Group::pack(q));
            f = std::array::from_fn(|c| {
                (0..5)
                    .map(|j| {
                        laws[c][j]
                            * f[(c + 2 * j).abs_diff(4).min(if N > 262272 {
                                LEVELS - 1
                            } else if N > 65664 {
                                (LEVELS - 1).min(767)
                            } else if N > 32896 {
                                (LEVELS - 1).min(383)
                            } else if N > 8320 {
                                255
                            } else {
                                127
                            })]
                    })
                    .sum::<f64>()
            });
        }
    }
    Rtable {
        q: rows.into_iter().map(Arc::from).collect(),
    }
}
type Mask = [u64; MAX / 64];
#[cfg_attr(reuse_prefix, derive(Clone))]
struct Node {
    s: State,
    mask: Mask,
    #[cfg(beam_trace)]
    path: Vec<usize>,
}
// A single worker owns the saved frontier for one input. At fixed
// depth, width and forecast within a family, prices agree until 12
// remaining steps in the original taper or 24 in the fine family.
// Count steps after the proposed edit. Keep the full ordered
// beam including locks and the best-so-far, not only the current leader.
#[cfg(reuse_prefix)]
#[derive(Default)]
pub(super) struct Prefix {
    shared: Option<Box<Checkpoint>>,
    pub(super) skipped: usize,
}

#[cfg(reuse_prefix)]
struct Checkpoint {
    key: (usize, usize, usize, i32, u64, bool),
    #[cfg(all(beam_trace, long_1m))]
    winning: Vec<usize>,
    original: Vec<i8>,
    nodes: Vec<Node>,
    best: Best,
}

pub(super) fn run<const N: usize>(
    orig: &State,
    mode: Mode,
    t: i32,
    sweeps: usize,
    seed: u64,
) -> Best {
    forecast::<N>(
        orig,
        mode,
        t,
        sweeps,
        seed,
        #[cfg(reuse_prefix)]
        None,
        "",
    )
}

pub(super) fn forecast<const N: usize>(
    orig: &State,
    mode: Mode,
    t: i32,
    sweeps: usize,
    seed: u64,
    #[cfg(reuse_prefix)] mut prefix: Option<&mut Prefix>,
    _tag: &str,
) -> Best {
    #[cfg(wide_forecast)]
    assert!(
        orig.full[..N]
            .iter()
            .all(|c| (c.unsigned_abs() as usize) < LEVELS - 4),
        "the forecast needs four spare units for site updates"
    );
    let width = mode.kind & 4095;
    let depth = 1 + (sweeps - 1) / width;
    let index_bits = if N > 1048576 {
        21
    } else if N > 524288 {
        20
    } else if N > 262144 {
        19
    } else if N > 131072 {
        18
    } else if N > 65536 {
        17
    } else if N > 32768 {
        16
    } else if N > 16384 {
        15
    } else if N > 4096 {
        14
    } else {
        12
    };
    let max_price = if N > 32896 || mode.power >= 370 {
        u32::MAX - 1
    } else {
        (u32::MAX >> index_bits) - 1
    };
    assert!((1..=horizon(N)).contains(&depth) && width * (depth - 1) + 1 == sweeps);
    let v = if matches!(mode.power, 370..=375 | 377) {
        370
    } else {
        mode.power
    };
    #[cfg(all(spectral, wide_forecast))]
    let take = match mode.power {
        371 | 374 | 375 | 377 | 380..=399 => 64,
        372 => 32,
        373 => 16,
        _ => 0,
    };
    #[cfg(all(spectral, wide_forecast))]
    let mut fft = (take > 0).then(|| {
        let start = orig.x[..N].iter().position(|&v| v != 0).unwrap();
        let end = orig.x[..N].iter().rposition(|&v| v != 0).unwrap() + 1;
        assert!(orig.x[start..end].iter().all(|x| x.abs() == 2));
        spectral::Projector::window(N, _tag, start, end)
    });
    let get_table = |v: usize| {
        #[cfg(all(long_1m, wide_forecast, long_256k))]
        if N > 262272 && v == 370 {
            return Arc::new(Rtable { q: vec![] });
        }
        // Only the horizons a search will consult are needed. A longer
        // cached table is interchangeable since the recurrence is forward.
        let last = if (380..390).contains(&v) {
            36.min(((depth - 1).min(24) * 140 + 50) / 100)
        } else if matches!(v, 325 | 330 | 335) {
            15
        } else {
            let h = ((depth - 1) * [100, 75, 125][mode.parity] + 50) / 100;
            if (380..400).contains(&mode.power) && depth <= 25 {
                0
            } else {
                h.min(horizon(N))
            }
        };
        let mut cache = TAB.get_or_init(Mutex::default).lock().unwrap();
        let slot = cache
            .entry((N, t, v))
            .or_insert_with(|| Arc::new(truncated::<N>(t, v, last)));
        if slot.q.len() <= last {
            *slot = Arc::new(truncated::<N>(t, v, last));
        }
        slot.clone()
    };
    let taper = (325..=339).contains(&v);
    let fork = (380..400).contains(&v);
    if fork {
        assert_eq!(mode.parity, 0);
    }
    let before = get_table(if fork {
        370
    } else if taper {
        317
    } else {
        v
    });
    let after = get_table(if fork {
        380 + v % 5 + if v >= 385 { 5 } else { 0 }
    } else if taper {
        v - v % 5
    } else {
        v
    });
    let switch = if fork {
        24
    } else if taper {
        [1, 2, 4, 8, 12][v % 5]
    } else {
        0
    };
    let mut best = Best {
        x: orig.signs::<N>(),
        quality: orig.quality::<N>(t),
        step: 0,
        tests: 0,
        kicks: 0,
        phase: 0,
        checks: 0,
        nodes: 0,
        rescued: 0,
    };
    let mut nodes = vec![Node {
        s: orig.clone(),
        #[cfg(beam_trace)]
        path: vec![],
        mask: {
            let mut locked = [0; MAX / 64];
            #[cfg(lock_prefix)]
            if let Some((_, inherited)) = _tag.split_once('~') {
                let start = orig.x[..N].iter().position(|&x| x != 0).unwrap();
                for s in inherited.split('.') {
                    let i = start.checked_add(s.parse::<usize>().unwrap()).unwrap();
                    assert!(i < N && orig.x[i] != 0);
                    assert!(locked[i / 64] & (1u64 << (i % 64)) == 0);
                    locked[i / 64] |= 1u64 << (i % 64);
                }
            }
            for i in 0..N {
                if orig.x[i] == 0 {
                    locked[i >> 6] |= 1 << (i & 63);
                }
            }
            locked
        },
    }];
    #[cfg(beam_trace)]
    let start = orig.x[..N].iter().position(|&x| x != 0).unwrap();
    let mut next = Vec::with_capacity(width);
    let mut fast = long_rank::Scanner::new();
    let mut opts = Vec::with_capacity(4 * width);
    let mut seen = std::collections::HashSet::<Mask>::with_capacity(width * 2);
    let mut keys = vec![RankKey::default(); N];
    #[cfg(all(beam_trace, long_1m))]
    let mut winning = Vec::new();
    #[cfg(not(wide_forecast))]
    let mut w = Weights::new(t + 4, 12, t, 5);
    #[cfg(not(reuse_prefix))]
    let begin = 1;
    #[cfg(reuse_prefix)]
    let boundary = depth.saturating_sub(if fork { 24 } else { 12 }).max(1);
    #[cfg(reuse_prefix)]
    let signature = (width, depth, mode.parity, t, seed, fork);
    #[cfg(reuse_prefix)]
    let share = boundary > 1 && (v == 317 || taper || fork);
    #[cfg(reuse_prefix)]
    let begin = if let Some(cache) = prefix.as_deref_mut() {
        cache.skipped = 0;
        if let Some(snap) = cache
            .shared
            .as_deref()
            .filter(|snap| share && snap.key == signature && snap.original == orig.x[..N])
        {
            nodes.clone_from(&snap.nodes);
            best = snap.best.clone();
            #[cfg(all(beam_trace, long_1m))]
            winning.clone_from(&snap.winning);
            cache.skipped = best.tests / N;
            boundary
        } else {
            1
        }
    } else {
        1
    };
    // A reused suffix never needs to rebuild the large forward checkpoints.
    #[cfg(all(long_1m, wide_forecast, long_256k))]
    let mut streamed = (N > 262272 && (!fork || depth - begin > switch)).then(|| {
        assert!(v == 370 || fork);
        let last = (((depth - 1) * [100, 75, 125][mode.parity] + 50) / 100).min(horizon(N));
        stream::Forecast::new(N, t, last)
    });
    for layer in begin..=depth {
        #[cfg(reuse_prefix)]
        if share && layer == boundary && begin == 1 {
            if let Some(cache) = prefix.as_deref_mut() {
                cache.shared = Some(Box::new(Checkpoint {
                    key: signature,
                    original: orig.x[..N].to_vec(),
                    nodes: nodes.clone(),
                    best: best.clone(),
                    #[cfg(all(beam_trace, long_1m))]
                    winning: winning.clone(),
                }));
            }
        }
        opts.clear();
        let width = next_width(mode.power, width, layer, depth, nodes.len());
        let mut h = depth - layer;
        let table = if h > switch { &before } else { &after };
        if h > 0 {
            let factor = if fork && h <= switch {
                [100, 100, 70, 140][(v - 380) / 5]
            } else {
                [100, 75, 125][mode.parity]
            };
            h = ((h * factor + 50) / 100).clamp(1, horizon(N));
        }
        #[cfg(not(wide_forecast))]
        {
            w.groups = Some(table.q[h].clone());
        }
        #[cfg(wide_forecast)]
        let prices: &[Group] = {
            #[cfg(all(long_1m, long_256k))]
            if let Some(forecast) = streamed
                .as_mut()
                .filter(|_| !fork || depth - layer > switch)
            {
                forecast.prices(h)
            } else {
                &table.q[h]
            }
            #[cfg(not(all(long_1m, long_256k)))]
            &table.q[h]
        };
        for (parent, node) in nodes.iter().enumerate() {
            let s = &node.s;
            #[cfg(wide_forecast)]
            unsafe {
                #[cfg(all(spectral, wide_forecast))]
                if let Some(q) = fft.as_mut().filter(|_| {
                    layer > 1
                        && h >= 8
                        && s.full[..N].iter().any(|c| c.unsigned_abs() > t as u16 + 4)
                }) {
                    q.rank::<N>(s, prices, &node.mask, take, &mut fast);
                    // Hits are impossible here. Only these freshly
                    // rescored sites can survive the parent selection.
                    #[cfg(not(scalar_projection))]
                    {
                        let count = q.selected.len();
                        if count >= 4 {
                            for (k, &i) in q.selected.iter().enumerate() {
                                keys[k] =
                                    (((fast.cost[i] + 1) as RankKey) << index_bits) | i as RankKey;
                            }
                            if count > 4 {
                                keys[..count].select_nth_unstable(4);
                            }
                            keys[..4].sort_unstable();
                            for &z in &keys[..4] {
                                opts.push((
                                    false,
                                    z >> index_bits,
                                    parent,
                                    (z & ((1 << index_bits) - 1)) as usize,
                                ));
                            }
                            best.tests += N;
                            continue;
                        }
                    }
                } else {
                    fast.wide::<N>(s, prices, t);
                }
                #[cfg(not(spectral))]
                fast.wide::<N>(s, prices, t);
            }
            #[cfg(not(wide_forecast))]
            let (cut, sparse) = unsafe {
                assert!(s.c[..N].iter().all(|z| z.unsigned_abs() <= 123));
                (_mm512_set1_epi8(t as i8), fast.screen::<N>(s, &w, t, 0))
            };
            for i in 0..N {
                #[cfg(wide_forecast)]
                let (p, hit) = (fast.cost[i], (fast.hit[i >> 6] >> (i & 63)) & 1 != 0);
                #[cfg(not(wide_forecast))]
                let (p, hit) = if sparse {
                    (fast.cost[i], (fast.hit[i >> 6] >> (i & 63)) & 1 != 0)
                } else {
                    unsafe { s.cost::<N, true>(i, &w, cut) }
                };
                let p = if hit { 0 } else { (p + 1) as u32 };
                let p = p.min(max_price);
                keys[i] = ((p as RankKey) << index_bits) | i as RankKey;
            }
            for (a, &word) in node.mask[..N / 64].iter().enumerate() {
                let mut f = word;
                while f != 0 {
                    keys[64 * a + f.trailing_zeros() as usize] = RankKey::MAX;
                    f &= f - 1;
                }
            }
            let count = if layer == 1 { width } else { 4 };
            keys.select_nth_unstable(count);
            keys[..count].sort_unstable();
            for (j, &z) in keys[..count].iter().enumerate() {
                let limit = if matches!(v, 315 | 317 | 318 | 325..=339 | 370 | 380..=399) {
                    4
                } else {
                    2
                };
                opts.push((
                    j >= limit,
                    z >> index_bits,
                    parent,
                    (z & ((1 << index_bits) - 1)) as usize,
                ));
            }
            best.tests += N;
        }
        // With the two-child preference the other two can enter when
        // leading candidates coincide after commuting a pair of edits.
        opts.sort_unstable();
        seen.clear();
        next.clear();
        for &(_, _, p, i) in &opts {
            let old = &nodes[p];
            let mut e = old.mask;
            e[i / 64] |= 1 << (i & 63);
            if !seen.insert(e) {
                continue;
            }
            let mut s = old.s.clone();
            s.flip::<N>(i);
            let q = s.quality::<N>(t);
            if q.0 <= t + 1 {
                #[cfg(odd_windows)]
                let word = odd::encode(
                    &s.signs::<N>()[..N]
                        .iter()
                        .copied()
                        .filter(|v| *v != 0)
                        .collect::<Vec<_>>(),
                );
                #[cfg(not(odd_windows))]
                let word = hex(&s.signs::<N>()[..N]);
                println!(
                    "rtx_hit,{seed},{},{},{width},{layer},{},{},{},{}",
                    mode.parity, mode.power, q.0, q.1, q.3, word
                );
            }
            #[cfg(beam_trace)]
            let path = {
                let mut path = old.path.clone();
                path.push(i - start);
                if (layer == 1 && next.is_empty()) || q < best.quality {
                    if N <= 262272 {
                        println!("beam_trace,{t},{},{},{},{},{path:?}", q.0, q.1, q.2, q.3);
                    } else {
                        #[cfg(long_1m)]
                        winning.clone_from(&path);
                    }
                }
                path
            };
            if layer == 1 && next.is_empty() {
                best.x = s.signs::<N>();
                best.step = 1;
                best.quality = q;
            }
            best.offer::<N>(&s, q, layer, 0);
            next.push(Node {
                s,
                mask: e,
                #[cfg(beam_trace)]
                path,
            });
            if next.len() == width {
                break;
            }
        }
        // GPU layout has a fixed width. Duplicate early entries only
        // when all shortlisted parents together provided too few children.
        let valid = next.len();
        for k in valid..width {
            let node = &next[k % valid];
            next.push(Node {
                s: node.s.clone(),
                mask: node.mask,
                #[cfg(beam_trace)]
                path: node.path.clone(),
            });
        }
        std::mem::swap(&mut nodes, &mut next);
        #[cfg(all(beam_trace, long_1m))]
        if N > 262272 && (layer == 1 || layer % 64 == 0) {
            println!(
                "progress,{layer},{depth},{},{},{}",
                best.quality.0, best.quality.1, best.quality.2
            );
        }
    }
    #[cfg(all(beam_trace, long_1m))]
    if N > 262272 {
        let q = best.quality;
        assert_eq!(winning.len(), best.step);
        println!("beam_trace,{t},{},{},{},{},{winning:?}", q.0, q.1, q.2, q.3);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(reuse_prefix)]
    #[test]
    fn shared_frontier_matches_uncached_runs() {
        let mut x = [-1i8; MAX];
        for i in 1..1009 {
            let j = (i * i + 1009 - 260) % 1009;
            x[j] = 1;
            if j + 1009 < 1024 {
                x[j + 1009] = 1;
            }
        }
        let mut prefix = Prefix::default();
        let sweeps = 1 + 16 * 17;
        for (v, par, t, change, expected) in [
            (317, 0, 22, false, 0),
            (334, 0, 22, false, 65),
            (339, 0, 22, false, 65),
            (325, 1, 22, false, 0),
            (328, 1, 22, false, 65),
            (317, 1, 21, false, 0),
            (334, 1, 21, true, 0),
            (317, 1, 21, false, 65),
        ] {
            if change {
                x[81] *= -1;
            }
            let state = State::new::<1024>(&x);
            let mode = Mode::parse(&format!("4112_{v}_{par}_2"));
            let plain = run::<1024>(&state, mode, t, sweeps, 44);
            let shared = forecast::<1024>(&state, mode, t, sweeps, 44, Some(&mut prefix), "");
            assert_eq!(prefix.skipped, expected);
            assert_eq!(
                (shared.quality, shared.step, shared.tests),
                (plain.quality, plain.step, plain.tests)
            );
            assert_eq!(shared.x, plain.x);
        }
    }

    #[cfg(all(reuse_prefix, spectral, wide_forecast, long_64k))]
    #[test]
    fn late_branches_match_uncached() {
        let mut x = [-1i8; MAX];
        for j in 1..1009 {
            let r = (j * j + 1009 - 260) % 1009;
            x[r] = 1;
            if r + 1009 < 1024 {
                x[r + 1009] = 1;
            }
        }
        let state = State::new::<1024>(&x);
        let mut prefix = Prefix::default();
        let budget = 1 + 16 * 32;
        let run = |v, u: &mut Prefix| {
            forecast::<1024>(
                &state,
                Mode::parse(&format!("4112_{v}_0_2")),
                22,
                budget,
                11,
                Some(u),
                "p1009_260_-1",
            )
        };
        let original = run(371, &mut Prefix::default());
        let _ = run(317, &mut prefix);
        for v in 380..400 {
            let mixed = run(v, &mut prefix);
            let plain = run(v, &mut Prefix::default());
            assert_eq!(prefix.skipped, if v == 380 { 0 } else { 1 + 16 * 7 });
            assert_eq!(
                (mixed.quality, mixed.step, mixed.tests),
                (plain.quality, plain.step, plain.tests)
            );
            assert_eq!(mixed.x, plain.x);
            if v == 380 {
                assert_eq!(mixed.x, original.x);
            }
        }
    }
    #[test]
    #[cfg(any(chance_rows, wide_forecast))]
    fn bounded_table_matches_full_forecast() {
        for v in [317, 330, 370, 380, 384, 389] {
            let full = init::<1024>(22, v);
            for last in [0, 1, 7, 9, 11, 23, 34, 37, 64] {
                let short = truncated::<1024>(22, v, last);
                assert_eq!(short.q.len(), full.q.len().min(last + 1));
                for (a, b) in full.q.iter().zip(&short.q) {
                    assert_eq!(a.len(), b.len());
                    for (u, w) in a.iter().zip(b.iter()) {
                        assert_eq!(u.values, w.values);
                    }
                }
            }
        }
    }
    #[test]
    fn raw_control() {
        let mut x = [-1i8; MAX];
        for i in 1..1009 {
            let j = (i * i + 1009 - 260) % 1009;
            x[j] = 1;
            if j + 1009 < 1024 {
                x[j + 1009] = 1;
            }
        }
        let state = State::new::<1024>(&x);
        for (v, width, e) in [(310, 16, 104476), (311, 16, 104476), (312, 32, 98864)] {
            let mode = Mode::parse(&format!("{}_{v}_0_2", 4096 + width));
            let best = run::<1024>(&state, mode, 22, 1 + width * 10, 0);
            assert_eq!((best.quality.0, best.quality.3), (22, e));
        }
    }
}
