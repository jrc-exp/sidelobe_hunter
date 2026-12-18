//! Beam search over complete sign sets, assigning one additional edit per
//! depth. Requires --cfg beam --cfg chance --cfg chance_rows --cfg sparse_cost.
//! Kind = 4096 + beam width, sweeps = 1 + width*(depth-1). The third field
//! controls cap smoothing. The fourth is the preferred sibling limit.
//! With --cfg pair_catch and --cfg long_ball use 8192 + width to test
//! exact two-site finishes, or 12288 + width to include endpoint slides.
//! --cfg shortlist adds 16384 * i to any of these kinds. For i=1..5
//! the preliminary rank omits rows with max price <= 16/32/64/128/256.
//! All shortlisted extensions get full scores. PSL is exact throughout.
//! --cfg full_select disables the lossless top-64 filter for timing.
use super::*;
use std::collections::HashSet;
use std::sync::OnceLock;

type Mask = [u64; MAX / 64];

struct Node {
    s: State,
    edits: Mask,
    #[cfg(beam_trace)]
    path: Vec<usize>,
}

#[cfg(beam_trace)]
fn trace(prefix: &[usize], i: usize, t: i32, q: Quality) {
    let mut path = prefix.to_vec();
    path.push(i);
    println!("beam_trace,{t},{},{},{},{},{:?}", q.0, q.1, q.2, q.3, path);
}

// Each of the 64 disjoint site classes supplies one score no larger
// than the greatest class minimum. The first 64 (price, site) pairs
// are therefore present after this filter. Keep all ties to get the
// original deterministic order, even if a class has no available site.
unsafe fn shortlist_candidates<const N: usize>(
    cost: &[i32; MAX],
    scores: &mut [(i32, usize)],
) -> usize {
    assert!(N <= MAX && N >= 64 && N % 64 == 0 && scores.len() >= N);
    let mut v = [_mm512_set1_epi32(i32::MAX); 4];
    for j in (0..N).step_by(64) {
        for q in 0..4 {
            v[q] = _mm512_min_epi32(
                v[q],
                _mm512_loadu_si512(cost.as_ptr().add(j + q * 16).cast()),
            );
        }
    }
    let top = _mm512_max_epi32(_mm512_max_epi32(v[0], v[1]), _mm512_max_epi32(v[2], v[3]));
    let cut = _mm512_set1_epi32(_mm512_reduce_max_epi32(top));
    let mut used = 0;
    for j in (0..N).step_by(16) {
        let a = _mm512_loadu_si512(cost.as_ptr().add(j).cast());
        let mut live = _mm512_cmple_epi32_mask(a, cut);
        while live != 0 {
            let i = j + live.trailing_zeros() as usize;
            live &= live - 1;
            scores[used] = (cost[i], i);
            used += 1;
        }
    }
    used
}

// Mode 252. Use the probability mass of completions via another
// shortlisted edit. The diagonal is forbidden. Form each pair once
// after applying its first edit, so a shared product cancels exactly.
// Never call this on a parent with less than eight units of headroom.
#[cfg(joint)]
fn continuation<const N: usize>(
    s: &mut State,
    top: &[(i32, usize)],
    next: &Weights,
    cut: __m512i,
) -> [i32; 8] {
    let n = top.len();
    assert!((2..=8).contains(&n));
    debug_assert!(s.c[..N].iter().all(|x| x.unsigned_abs() <= 119));
    let mut pairs = [[i32::MAX; 8]; 8];
    for (j, &(_, i)) in top[..n - 1].iter().enumerate() {
        s.flip::<N>(i);
        for (k, &(_, a)) in top.iter().enumerate().skip(j + 1) {
            let price = unsafe { s.cost::<N, true>(a, next, cut).0 };
            pairs[j][k] = price;
            pairs[k][j] = price;
        }
        s.flip::<N>(i);
    }
    let mut scores = [0; 8];
    for j in 0..n {
        let best = *pairs[j][..n].iter().min().unwrap();
        let sum: f64 = pairs[j][..n]
            .iter()
            .map(|&v| (-((v - best) as f64) / 2048.).exp())
            .sum();
        scores[j] = best - (sum.ln() * 2048.).round() as i32;
    }
    scores
}

fn noise(rng: &mut Rng) -> i32 {
    static TABLE: OnceLock<Vec<i32>> = OnceLock::new();
    let values = TABLE.get_or_init(|| {
        (0..16384)
            .map(|i| {
                let u = (i as f64 + 0.5) / 16384.;
                (-2048. * (-u.ln()).ln()).round() as i32
            })
            .collect()
    });
    values[rng.pick(values.len())]
}

// The completion estimate is common to all parents at a given depth.
// Gumbel perturbations trade score for a more diverse set of corrections.
fn horizon(mode: Mode, remaining: usize) -> (usize, i32) {
    let (factor, temp) = match mode.power {
        201 => (1., 0),
        #[cfg(horizon_control)]
        253 | 254 => (1., 0),
        202 => (0.45, 0),
        203 => (0.45, 4),
        204 => (1., 8),
        205 => (0.2, 3),
        206 => (0.75, 2),
        207 => (1.7, 2),
        208 => (0.65, 0),
        209 => (0.80, 0),
        210 => (1.20, 0),
        211 => (1.50, 0),
        212 => (2.00, 0),
        #[cfg(joint)]
        213..=216 => (1., 0),
        #[cfg(fitted)]
        217..=220 => (1., 0),
        #[cfg(fringe)]
        233..=240 | 252 => (1., 0),
        #[cfg(teacher)]
        241..=248 => (1., 0),
        #[cfg(overlap)]
        249..=251 => (1., 0),
        _ => unreachable!(),
    };
    let t = (remaining as f64 * factor).max(0.125);
    let idx = chance::TIMES
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - t).abs().total_cmp(&(b.1 - t).abs()))
        .unwrap()
        .0;
    (idx, temp)
}

#[cfg(pair_catch)]
fn finish<const N: usize>(
    best: &mut Best,
    s: &State,
    trial: Quality,
    t: i32,
    step: usize,
    mode: Mode,
) {
    if mode.kind & 8192 == 0 || best.quality.0 <= t || trial.0 > t + 8 || trial.2 > 64 {
        return;
    }
    best.checks += 1;
    let shift = i32::from(mode.kind & 4096 != 0);
    let (found, nodes) = ball::windows::rescue(&s.signs::<N>()[..N], &s.c, t, shift, 2);
    best.nodes += nodes;
    if let Some((d, _, y)) = found {
        let mut z = [0; MAX];
        z[..N].copy_from_slice(&y);
        let solved = State::new::<N>(&z);
        let q = solved.quality::<N>(t);
        assert!(q.0 <= t);
        if q < best.quality {
            best.offer::<N>(&solved, q, step, d);
            best.rescued = step;
        }
    }
}

pub(super) fn run<const N: usize>(
    original: &State,
    mode: Mode,
    t: i32,
    sweeps: usize,
    seed: u64,
    bank: &chance::Bank,
) -> Best {
    let width = mode.kind & 4095;
    let depth = 1 + (sweeps - 1) / width;
    assert!(width <= N / 2 && depth < N / 2);
    #[cfg(overlap)]
    let repeated = overlap::Repeat::detect::<N>(original, mode, t, depth);
    let mut rng = Rng(seed);
    let mut front = Vec::with_capacity(width);
    let mut next = Vec::with_capacity(width);
    front.push(Node {
        s: original.clone(),
        #[cfg(not(odd_windows))]
        edits: [0; MAX / 64],
        #[cfg(odd_windows)]
        edits: {
            let mut locked = [0; MAX / 64];
            for i in 0..N {
                if original.x[i] == 0 {
                    locked[i / 64] |= 1 << (i % 64);
                }
            }
            locked
        },
        #[cfg(beam_trace)]
        path: vec![],
    });
    let q = original.quality::<N>(t);
    let mut best = Best {
        x: original.signs::<N>(),
        quality: q,
        step: 0,
        tests: 0,
        kicks: 0,
        phase: 0,
        checks: 0,
        nodes: 0,
        rescued: 0,
    };
    let mut fast = long_rank::Scanner::new();
    let mut scores = vec![(0i32, 0usize); N];
    let mut options = Vec::with_capacity(width * width);
    let mut distinct = HashSet::<Mask>::with_capacity(width * 2);
    #[cfg(probe_trace)]
    let mut trajectory = Vec::with_capacity(depth);
    for step in 1..=depth {
        let remaining = depth - step;
        #[cfg(horizon_control)]
        let remaining = match (mode.power, remaining) {
            (_, 0) => 0,
            (253, _) => 1,
            (254, _) => depth - 1,
            _ => remaining,
        };
        let (horizon, temperature) = horizon(mode, remaining);
        let mut table = Weights::new(t + 4, 12, t, mode.parity);
        let mut index = mode.parity;
        if matches!(mode.power, 217 | 218) || (matches!(mode.power, 219 | 220) && depth - step > 7)
        {
            index += 22;
        }
        if matches!(mode.power, 241 | 248) {
            index += 33;
        }
        table.groups = Some(bank.get(horizon, index));
        #[cfg(overlap)]
        let repeat = repeated.as_ref().filter(|r| r.active(depth - step));
        #[cfg(overlap)]
        if let Some(r) = repeat {
            if r.eighths > 0 {
                table.groups = Some(bank.ends[r.eighths - 1][horizon].clone());
            }
        }
        #[cfg(teacher)]
        let fitted = if (242..=247).contains(&mode.power)
            && depth - step
                >= match mode.power {
                    243 => 8,
                    244 | 247 => 15,
                    _ => 0,
                } {
            let mut alt = Weights::new(t + 4, 12, t, mode.parity);
            alt.groups = Some(bank.get(horizon, mode.parity + 33));
            Some(alt)
        } else {
            None
        };
        options.clear();
        for (parent, node) in front.iter_mut().enumerate() {
            let s = &mut node.s;
            #[cfg(not(high_lags))]
            if s.c[..N].iter().any(|v| v.unsigned_abs() > 123) {
                continue;
            }
            let cap = best.quality.0 - 1;
            let cut = unsafe { _mm512_set1_epi8(cap as i8) };
            #[cfg(shortlist)]
            let cutoff = [0, 16, 32, 64, 128, 256][mode.kind >> 14];
            #[cfg(not(shortlist))]
            let cutoff = 0;
            #[cfg(not(high_lags))]
            let sparse = unsafe { fast.screen::<N>(s, &table, cap, cutoff) };
            #[cfg(high_lags)]
            let sparse = if cap >= 124 || s.full[..N].iter().any(|v| v.unsigned_abs() > 123) {
                assert!(cutoff == 0 && mode.power == 201);
                unsafe {
                    odd::wide_scan::<N>(s, &table, cap, &mut fast);
                }
                true
            } else {
                unsafe { fast.screen::<N>(s, &table, cap, cutoff) }
            };
            #[cfg(overlap)]
            let penalty =
                repeat.map(|r| r.adjustments::<N>(s, &node.edits, step, depth - step, t, &table));
            #[cfg(overlap)]
            if sparse {
                if let Some(adjust) = &penalty {
                    adjust.add::<N>(s, &mut fast.cost);
                }
            }
            let mut offer = |s: &mut State, i: usize| {
                s.flip::<N>(i);
                let trial = s.quality::<N>(t);
                #[cfg(beam_trace)]
                if trial < best.quality {
                    trace(&node.path, i, t, trial);
                }
                best.offer::<N>(s, trial, step, 0);
                s.flip::<N>(i);
            };
            let count =
                if !cfg!(full_select) && sparse && cutoff != 0 && temperature == 0 && width <= 32 {
                    // The exact one-edit test is independent of the approximate
                    // prices. Visit every hit, in increasing order as before.
                    for (b, &edits) in node.edits[..N / 64].iter().enumerate() {
                        let mut excluded = edits;
                        while excluded != 0 {
                            fast.cost[64 * b + excluded.trailing_zeros() as usize] = i32::MAX;
                            excluded &= excluded - 1;
                        }
                        let mut live = fast.hit[b] & !edits;
                        while live != 0 {
                            offer(s, 64 * b + live.trailing_zeros() as usize);
                            live &= live - 1;
                        }
                    }
                    unsafe { shortlist_candidates::<N>(&fast.cost, &mut scores) }
                } else {
                    for i in 0..N {
                        if node.edits[i / 64] >> (i % 64) & 1 != 0 {
                            scores[i] = (i32::MAX, i);
                            continue;
                        }
                        let (score, hit) = if sparse {
                            (fast.cost[i], fast.hit[i / 64] >> (i % 64) & 1 != 0)
                        } else {
                            let (price, hit) = unsafe { s.cost::<N, true>(i, &table, cut) };
                            #[cfg(overlap)]
                            let price = price + penalty.as_ref().map_or(0, |a| a.at::<N>(s, i));
                            (price, hit)
                        };
                        if hit {
                            offer(s, i);
                        }
                        let g = if temperature == 0 {
                            0
                        } else {
                            noise(&mut rng) * temperature / 8
                        };
                        scores[i] = (score - g, i);
                    }
                    N
                };
            best.tests += N;
            let scores = &mut scores[..count];
            #[cfg(shortlist)]
            let scores = if sparse && cutoff != 0 {
                let keep = (2 * width).max(48).min(N - 1);
                if keep < count {
                    scores.select_nth_unstable(keep);
                }
                for (score, i) in &mut scores[..keep] {
                    let exact = unsafe { s.cost::<N, true>(*i, &table, cut).0 };
                    #[cfg(overlap)]
                    let exact = exact + penalty.as_ref().map_or(0, |a| a.at::<N>(s, *i));
                    *score += exact - fast.cost[*i];
                }
                &mut scores[..keep]
            } else {
                scores
            };
            #[cfg(teacher)]
            let scores = if let Some(ref alt) = fitted {
                let k = if step == 1 { 2 * width } else { 24 };
                let len = k.min(scores.len());
                if len < scores.len() {
                    scores.select_nth_unstable(len);
                }
                for (score, i) in &mut scores[..len] {
                    let price = unsafe { s.cost::<N, true>(*i, alt, cut).0 };
                    *score = match mode.power {
                        245 => (3 * (*score) + price) / 4,
                        246 | 247 => (*score + price) / 2,
                        _ => price,
                    };
                }
                &mut scores[..len]
            } else {
                scores
            };
            // The global top width among unique children must be among
            // the top width from each parent, even after merging paths.
            #[cfg(joint)]
            if matches!(mode.power,213..=216|218|220|233..=252)
                && (2..=if mode.power >= 215 { 15 } else { 7 }).contains(&(depth - step))
            {
                let g = bank.geometry[mode.parity].as_ref().unwrap();
                let mut available = [2u8; MAX / 2];
                for (b, &bits) in node.edits[..N / 64].iter().enumerate() {
                    let mut set = bits;
                    while set != 0 {
                        let i = b * 64 + set.trailing_zeros() as usize;
                        available[i.min(N - 1 - i)] -= 1;
                        set &= set - 1;
                    }
                }
                // Re-rank a small shortlist. When there is only one
                // parent, include enough options to fill the beam.
                let take = if step == 1 {
                    (width * 2).min(scores.len() - 1)
                } else {
                    8.min(width)
                };
                scores.select_nth_unstable(take);
                let continuation_scores = if mode.power == 252
                    && step > 1
                    && s.c[..N].iter().all(|x| x.unsigned_abs() <= 119)
                {
                    scores[..take].sort_unstable();
                    let (idx, _) = self::horizon(mode, depth - step - 1);
                    let mut after = Weights::new(t + 4, 12, t, mode.parity);
                    after.groups = Some(bank.get(idx, mode.parity));
                    Some(continuation::<N>(s, &scores[..take], &after, cut))
                } else {
                    None
                };
                for (j, &(score, i)) in scores[..take].iter().enumerate() {
                    let d = i.min(N - 1 - i);
                    available[d] -= 1;
                    s.flip::<N>(i);
                    let joint = g.price::<N>(&s.c, &available[..N / 2], depth - step, step);
                    s.flip::<N>(i);
                    available[d] += 1;
                    options.push((
                        if matches!(mode.power, 214 | 216) {
                            (joint + score) / 2
                        } else if let Some(p) = &continuation_scores {
                            ((joint as f64 + 3. * p[j] as f64) * 0.25).round() as i32
                        } else {
                            joint
                        },
                        parent,
                        i,
                    ));
                }
                continue;
            }
            if scores.len() > width {
                scores.select_nth_unstable(width);
            }
            for &(score, i) in &scores[..width.min(scores.len())] {
                options.push((score, parent, i));
            }
        }
        options.sort_unstable();
        #[cfg(probe_trace)]
        if let Some(&(x, _, _)) = options.first() {
            trajectory.push(x);
        }
        let mut siblings = vec![0usize; front.len()];
        distinct.clear();
        next.clear();
        for limit in [
            if step == 1 || mode.kick == 0 {
                width
            } else {
                mode.kick
            },
            width,
        ] {
            for &(_, parent, i) in &options {
                if next.len() == width {
                    break;
                }
                if siblings[parent] >= limit {
                    continue;
                }
                let mut edits = front[parent].edits;
                edits[i / 64] |= 1u64 << (i % 64);
                if !distinct.insert(edits) {
                    continue;
                }
                siblings[parent] += 1;
                let mut s = front[parent].s.clone();
                s.flip::<N>(i);
                let trial = s.quality::<N>(t);
                #[cfg(beam_trace)]
                if trial < best.quality {
                    trace(&front[parent].path, i, t, trial);
                }
                best.offer::<N>(&s, trial, step, 0);
                #[cfg(pair_catch)]
                if match mode.power {
                    239 | 243..=252 => (1..=6).contains(&(depth - step)),
                    240 => (2..=6).contains(&(depth - step)),
                    _ => true,
                } {
                    finish::<N>(&mut best, &s, trial, t, step, mode);
                }
                next.push(Node {
                    s,
                    edits,
                    #[cfg(beam_trace)]
                    path: {
                        let mut path = front[parent].path.clone();
                        path.push(i);
                        path
                    },
                });
            }
        }
        // Check a few children about to be discarded without increasing
        // the number of ordinary sweeps. Non-retained states are never
        // used as parents. Duplicate edits commute even across parents.
        #[cfg(all(fringe, pair_catch))]
        if matches!(mode.power,233..=240|243..=252) && best.quality.0 > t {
            let (levels, factor) = match mode.power {
                233 => (0..3, 1),
                234 => (0..6, 2),
                235 => (0..10, 3),
                236 => (0..4, 6),
                237 => (3..5, 2),
                238 => (3..6, 4),
                239 | 240 | 243..=252 => (3..7, 3),
                _ => unreachable!(),
            };
            if levels.contains(&(depth - step)) {
                let mut extra = 0;
                for &(_, parent, i) in &options {
                    if extra == factor * width || best.quality.0 <= t {
                        break;
                    }
                    let mut edits = front[parent].edits;
                    edits[i / 64] |= 1u64 << (i % 64);
                    if !distinct.insert(edits) {
                        continue;
                    }
                    extra += 1;
                    let s = &mut front[parent].s;
                    s.flip::<N>(i);
                    finish::<N>(&mut best, s, s.quality::<N>(t), t, step, mode);
                    s.flip::<N>(i);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        std::mem::swap(&mut next, &mut front);
    }
    #[cfg(probe_trace)]
    println!("probe,{seed},{trajectory:?}");
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residue_minima_preserve_all_64_best_pairs() {
        let mut scores = vec![(0, 0); MAX];
        for pass in 0..96 {
            let mut prices = std::array::from_fn(|j| {
                let r = mix((pass * MAX + j) as u64);
                match pass % 6 {
                    0 => (r % 17) as i32,
                    1 => 9001,
                    2 => j as i32,
                    3 => -(j as i32),
                    _ => (r >> 32) as i32,
                }
            });
            if pass % 7 == 0 {
                for j in (3..MAX).step_by(64) {
                    prices[j] = i32::MAX;
                }
            }
            for j in 0..(pass * 5) {
                prices[mix(j as u64) as usize % MAX] = i32::MAX;
            }
            let mut reference: Vec<_> = (0..MAX).map(|i| (prices[i], i)).collect();
            reference.sort_unstable();
            let n = unsafe { shortlist_candidates::<MAX>(&prices, &mut scores) };
            assert!(n >= 64);
            scores[..n].sort_unstable();
            assert_eq!(scores[..64], reference[..64]);
        }
    }

    #[test]
    #[cfg(joint)]
    fn continuation_matches_direct_pairs() {
        const N: usize = 1024;
        let h = include_str!("fixtures/n1024_psl22_e98424.json");
        let x = parse(
            h.split("\"hex\": \"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap(),
            N,
        );
        let mut state = State::new::<N>(&x);
        let start = state.clone();
        let mode = Mode::parse("4128_201_5_2");
        let bank = chance::Bank::new::<N>(22, &[("", mode)]);
        let mut after = Weights::new(26, 12, 22, 5);
        let idx = horizon(mode, 3).0;
        after.groups = Some(bank.get(idx, 5));
        let cut = unsafe { _mm512_set1_epi8(22) };
        let sites = [0, 1, 2, 478, 513, N - 2, N - 1, 81].map(|i| (0, i));
        for n in [2, 5, 8] {
            let scores = continuation::<N>(&mut state, &sites[..n], &after, cut);
            assert_eq!(state.c, start.c);
            assert_eq!(state.x, start.x);
            assert_eq!(state.rev, start.rev);
            for (j, &(_, a)) in sites[..n].iter().enumerate() {
                let mut mass = 0.;
                for &(_, b) in &sites[..n] {
                    if a == b {
                        continue;
                    }
                    let mut y = x;
                    y[a] *= -1;
                    y[b] *= -1;
                    let flipped = State::new::<N>(&y);
                    let cost = unsafe { flipped.cost::<N, false>(0, &after, cut).0 };
                    mass += (-(cost as f64) / 2048.).exp();
                }
                assert_eq!(scores[j], (-mass.ln() * 2048.).round() as i32);
            }
        }
    }

    #[test]
    fn planted_one_site() {
        let h = include_str!("fixtures/n1024_psl22_e98424.json");
        let mut x = parse(
            h.split("\"hex\": \"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap(),
            1024,
        );
        x[3] *= -1;
        let start = State::new::<1024>(&x);
        let mode = Mode::parse("4112_203_5_3");
        let bank = chance::Bank::new::<1024>(22, &[("", mode)]);
        let result = run::<1024>(&start, mode, 22, 1 + 16 * 5, 12, &bank);
        assert!(result.quality.0 <= 22);
        assert_eq!(result.tests, 1024 * (1 + 16 * 5));
        assert_eq!(
            result.quality,
            State::new::<1024>(&result.x).quality::<1024>(22)
        );
        assert_eq!(
            result.step,
            result.x[..1024]
                .iter()
                .zip(x)
                .filter(|(a, b)| **a != *b)
                .count()
        );
    }
}
