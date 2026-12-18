//! A lag-dependent cost for the CPU search. Estimate the probability that
//! a lag will meet its cap after a Poisson-distributed number of random
//! single flips. This ranks moves only; the actual PSL remains exact.
use super::*;
use std::sync::Arc;
#[cfg(teacher)]
#[path = "long_learned.rs"]
mod learned_rows;

pub(super) const TIMES: [f64; 19] = [
    0.375, 0.625, 1., 1.5, 2.25, 3.25, 4.75, 7., 10., 15., 22., 32., 48., 64., 96., 128., 0.125,
    0.20, 0.25,
];

// Both lag models use the same soft boundary when ranking moves.
pub(super) fn terminal(offset: i32, parity: usize) -> f64 {
    match offset {
        v if v <= 0 => 1.,
        1 => 0.5 - 0.05 * parity as f64,
        _ => 0.,
    }
}

#[derive(Clone, Copy)]
pub(super) struct Table {
    pub(super) lo: [__m512i; 2],
    pub(super) hi: [__m512i; 2],
    #[cfg(chance_rows)]
    pub(super) values: [u16; 128],
    #[cfg(chance_rows)]
    pub(super) first: i32,
    #[cfg(row_filter)]
    pub(super) first_over: [i32; 6],
}
impl Table {
    pub(super) fn pack(a: [u16; 128]) -> Self {
        unsafe {
            Self {
                lo: std::mem::transmute::<[u8; 128], [__m512i; 2]>(a.map(|v| v as u8)),
                hi: std::mem::transmute::<[u8; 128], [__m512i; 2]>(a.map(|v| (v >> 8) as u8)),
                #[cfg(chance_rows)]
                values: a,
                #[cfg(chance_rows)]
                first: a.iter().position(|&v| v != 0).unwrap_or(128) as i32,
                #[cfg(row_filter)]
                first_over: [0, 16, 32, 64, 128, 256]
                    .map(|cut| a.iter().position(|&v| v > cut).unwrap_or(128) as i32),
            }
        }
    }
}

pub(super) struct Bank {
    tables: Vec<Vec<Arc<[Table]>>>,
    #[cfg(overlap)]
    pub(super) ends: Vec<Vec<Arc<[Table]>>>,
    #[cfg(joint)]
    pub(super) geometry: Vec<Option<joint::Geometry>>,
}

// Learned price slopes from scripts/long_psl_fit.py. Use sequences
// of a different length from the search. Each row is a price segment and
// the columns cover [0,1/8,1/4,1/2,3/4,7/8,1] as fractions of N.
#[cfg(fitted)]
fn learned(n: usize, k: usize, prices: [u16; 128]) -> [u16; 128] {
    let rates = if n == 2048 {
        [
            [77, 81, 78, 74, 65, 30],
            [47, 58, 62, 50, 44, 33],
            [35, 51, 50, 41, 38, 29],
        ]
    } else {
        [
            [87, 87, 87, 98, 89, 36],
            [60, 69, 72, 63, 56, 26],
            [36, 62, 64, 52, 49, 30],
        ]
    };
    let b = [0, 1, 2, 2, 3, 3, 4, 5][8 * (k - 1) / n];
    prices.map(|v| {
        let a = v as u32;
        let r = a.min(410) * rates[0][b]
            + (a.min(2048) - a.min(410)) * rates[1][b]
            + a.saturating_sub(2048) * rates[2][b];
        ((r + 50) / 100) as u16
    })
}

// Observed edit mass by distance to the nearest endpoint. Each distinct
// screened sequence contributed unit total mass. Transfer between lengths
// so no test sequence was used to train its own distribution.
fn profile(n: usize) -> [usize; 10] {
    if n == 2048 {
        // 1,414 different 4096-bit witnesses with PSL <= 46
        [2207, 1329, 1065, 968, 1008, 957, 722, 567, 404, 772]
    } else {
        // 508 different 2048-bit witnesses with PSL <= 32
        [2659, 1237, 840, 835, 855, 978, 771, 391, 389, 1045]
    }
}
fn edge_mass(n: usize, k: usize) -> f64 {
    let p = profile(n);
    let u = 20 * k / n;
    let w = p[..u].iter().sum::<usize>() as f64
        + if u < 10 {
            p[u] as f64 * ((20 * k) % n) as f64 / n as f64
        } else {
            0.
        };
    w / p.iter().sum::<usize>() as f64
}
pub(super) fn draw(n: usize, rng: &mut Rng) -> usize {
    let p = profile(n);
    let mass = p.iter().sum::<usize>();
    let code = rng.pick(2 * n * mass);
    let mut v = code % (n * mass);
    for (j, &weight) in p.iter().enumerate() {
        if v < n * weight {
            let d = (j * n + v / weight) / 20;
            return if code >= n * mass { n - 1 - d } else { d };
        }
        v -= n * weight;
    }
    unreachable!()
}

// Number of positions with 2, 1 or 0 incident products at lag k. When
// k >= n/2 the edges are disjoint and this one-step law is exact at
// a physical (k,c). Otherwise approximate two incident signs by a draw
// without replacement from all n-k edge products.
pub(super) fn law(n: usize, k: usize, c: usize, biased: bool) -> [f64; 5] {
    let m = (n - k) as f64;
    let uniform = n.saturating_sub(2 * k) as f64;
    let (two, one) = if !biased {
        (uniform, 2. * (m - uniform))
    } else if k * 2 < n {
        let one = edge_mass(n, k) * n as f64;
        (n as f64 - one, one)
    } else {
        (0., edge_mass(n, n - k) * n as f64)
    };
    let none = n as f64 - two - one;
    let pos = ((m + c as f64) * 0.5).min(m);
    let neg = m - pos;
    let plus = if pos >= 1. && m > 1. {
        pos * (pos - 1.) / m / (m - 1.)
    } else {
        0.
    };
    let minus = if neg >= 1. && m > 1. {
        neg * (neg - 1.) / m / (m - 1.)
    } else {
        0.
    };
    [
        two * plus,
        one * pos / m,
        none + two * (1. - plus - minus),
        one * neg / m,
        two * minus,
    ]
    .map(|v| v / n as f64)
}

fn horizons(n: usize, k: usize, target: i32, index: usize) -> [[u16; 128]; TIMES.len()] {
    let parity = index % 11;
    let laws: [_; 128] = std::array::from_fn(|c| law(n, k, c, index >= 11));
    by_law(target, parity, laws)
}

// Place an additional fraction of future edits near either end. Use a
// fixed endpoint band of width 75*N/4096 and round the mixture to eighths
// so all starts can share the same tables. At distance min(k,N-k) from
// the end, an edit in this band touches one product with probability u.
#[cfg(overlap)]
fn edge_law(n: usize, k: usize, c: usize, eighths: usize) -> [f64; 5] {
    let mut q = law(n, k, c, false);
    let f = eighths as f64 / 8.;
    let d = k.min(n - k) as f64;
    let band = n as f64 * 75. / 4096.;
    let u = (d / band).min(1.);
    let positive = (0.5 + 0.5 * c as f64 / (n - k) as f64).min(1.);
    let uniform = 2. * d / n as f64;
    let ratio = if uniform >= 1. {
        0.
    } else {
        (1. - u) / (1. - uniform)
    };
    let edge = [
        q[0] * ratio,
        u * positive,
        q[2] * ratio,
        u * (1. - positive),
        q[4] * ratio,
    ];
    for j in 0..5 {
        q[j] += (edge[j] - q[j]) * f;
    }
    q
}

fn by_law(target: i32, parity: usize, laws: [[f64; 5]; 128]) -> [[u16; 128]; TIMES.len()] {
    let mut smooth = [[0.; 128]; TIMES.len()];
    let mut weights = TIMES.map(|t| (-t).exp());
    let mut ok: [f64; 128] = std::array::from_fn(|c| terminal(c as i32 - target, parity));
    for step in 0..256 {
        for i in 0..TIMES.len() {
            for c in 0..128 {
                smooth[i][c] += weights[i] * ok[c];
            }
            weights[i] *= TIMES[i] / (step + 1) as f64;
        }
        ok = std::array::from_fn(|c| {
            let mut v = 0.;
            for d in 0..5 {
                let j = (c as i32 + 2 * d as i32 - 4).unsigned_abs() as usize;
                if j < 128 {
                    v += laws[c][d] * ok[j];
                }
            }
            v
        });
    }
    smooth.map(|r| r.map(|v| (-v.clamp(1e-14, 1.).ln() * 2048.).round() as u16))
}

impl Bank {
    pub(super) fn new<const N: usize>(t: i32, modes: &[(&str, Mode)]) -> Self {
        let mut tables = vec![Vec::new(); 44];
        for (_, mode) in modes {
            let par = mode.parity + 11 * usize::from((221..=232).contains(&mode.power));
            if mode.power < 200
                || matches!(mode.power, 310..=318 | 325..=339 |370..=375 | 377 | 380..=399)
                || !tables[par].is_empty()
            {
                continue;
            }
            let mut stack = vec![Vec::new(); TIMES.len()];
            for b in 0..N / 64 {
                let prices = horizons(N, b * 64 + 32, t, par);
                for (row, table) in stack.iter_mut().zip(prices) {
                    row.push(Table::pack(table));
                }
            }
            tables[par] = stack.into_iter().map(Arc::from).collect();
        }
        #[cfg(overlap)]
        let ends = if modes.iter().any(|(_, m)| matches!(m.power, 250 | 251)) {
            (1..=8)
                .map(|q| {
                    let mut stack = vec![Vec::new(); TIMES.len()];
                    for b in 0..N / 64 {
                        let laws = std::array::from_fn(|c| edge_law(N, 64 * b + 32, c, q));
                        for (row, table) in stack.iter_mut().zip(by_law(t, 5, laws)) {
                            row.push(Table::pack(table));
                        }
                    }
                    stack.into_iter().map(Arc::from).collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        #[cfg(fitted)]
        for (_, m) in modes {
            let par = m.parity;
            if !(217..=220).contains(&m.power) || !tables[par + 22].is_empty() {
                continue;
            }
            tables[par + 22] = tables[par]
                .iter()
                .map(|rows: &Arc<[Table]>| {
                    let data: Vec<Table> = rows
                        .iter()
                        .enumerate()
                        .map(|(b, g)| Table::pack(learned(N, b * 64 + 1, g.values)))
                        .collect();
                    Arc::from(data)
                })
                .collect();
        }
        #[cfg(teacher)]
        for (_, mode) in modes {
            let par = mode.parity;
            if (241..=248).contains(&mode.power) && tables[par + 33].is_empty() {
                tables[par + 33] = learned_rows::fitted::<N>(&tables[par], t);
            }
        }
        #[cfg(joint)]
        let geometry = (0..11)
            .map(|p| {
                modes
                    .iter()
                    .any(|(_, m)| m.parity == p && matches!(m.power,213..=216|218|220|233..=252))
                    .then(|| joint::Geometry::new::<N>(t, p))
            })
            .collect();
        Self {
            tables,
            #[cfg(overlap)]
            ends,
            #[cfg(joint)]
            geometry,
        }
    }

    pub(super) fn get(&self, idx: usize, par: usize) -> Arc<[Table]> {
        self.tables[par][idx].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(overlap)]
    #[test]
    fn concentrated_endpoint_distribution() {
        for n in [1024, 2048, 4096] {
            for k in 1..n {
                for c in [0, 15, 75, 120] {
                    for j in [0, 3, 8] {
                        let q = edge_law(n, k, c, j);
                        assert!((q.iter().sum::<f64>() - 1.).abs() < 1e-10);
                        assert!(q.iter().all(|&a| a >= -1e-10));
                        if j == 0 {
                            assert_eq!(q, law(n, k, c, false));
                        }
                        if j == 8 && k.min(n - k) >= 75 {
                            assert!((q[1] + q[3] - 1.).abs() < 1e-10);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn last_half_is_exact() {
        let n = 128;
        let x: Vec<i8> = (0..n)
            .map(|i| if mix(i as u64) & 1 == 0 { 1 } else { -1 })
            .collect();
        let c = direct(&x);
        for k in 64..n {
            let v = c[k - 1];
            let mut exact = [0.; 5];
            for i in 0..n {
                let mut y = x.clone();
                y[i] *= -1;
                let next = direct(&y)[k - 1];
                exact[(2 + (next - v) * (if v < 0 { -1 } else { 1 }) / 2) as usize] +=
                    1. / n as f64;
            }
            let estimated = law(n, k, v.unsigned_abs() as usize, false);
            for j in 0..5 {
                assert!((estimated[j] - exact[j]).abs() < 1e-10);
            }
        }
    }
    #[test]
    fn profile_geometry() {
        for n in [1024, 2048, 4096] {
            assert_eq!(edge_mass(n, 0), 0.);
            assert_eq!(edge_mass(n, n / 2), 1.);
            for k in 1..n {
                let prob = law(n, k, 0, true);
                assert!((prob.iter().sum::<f64>() - 1.).abs() < 1e-10);
                assert!(prob.iter().all(|&v| v >= -1e-9));
            }
            let mut rng = Rng(400788);
            let mut bins = [0usize; 10];
            for _ in 0..200000 {
                let x = draw(n, &mut rng);
                bins[x.min(n - x - 1) * 20 / n] += 1;
            }
            for (&observed, expected) in bins.iter().zip(profile(n)) {
                assert!((observed as f64 / 20. - expected as f64).abs() < 100.);
            }
        }
    }
    #[test]
    fn every_lookup_and_direct_sum() {
        let n = 1024;
        let mut x = [0; MAX];
        for a in &mut x[..n] {
            *a = -1;
        }
        for i in 0..1019 {
            x[(i * i + 1019 - 225) % 1019] = 1;
        }
        for i in 1019..n {
            x[i] = x[i - 1019];
        }
        let s = State::new::<1024>(&x);
        let label = "10_201_5_1".to_owned();
        let bank = Bank::new::<1024>(21, &[(&label, Mode::parse(&label))]);
        let tables: Vec<_> = (0..16).map(|b| horizons(n, 64 * b + 32, 21, 5)).collect();
        for index in 0..TIMES.len() {
            let mut w = Weights::new(40, 12, 21, 5);
            w.groups = Some(bank.get(index, 5));
            let mut y = s.clone();
            #[cfg(chance_rows)]
            let mut scanner = long_rank::Scanner::new();
            #[cfg(chance_rows)]
            unsafe {
                assert!(scanner.scan::<1024>(&s, &w, 21));
            }
            for i in 0..n {
                let v = unsafe { s.cost::<1024, true>(i, &w, _mm512_set1_epi8(21)) };
                #[cfg(chance_rows)]
                assert_eq!(
                    (scanner.cost[i], (scanner.hit[i / 64] >> (i % 64)) & 1 != 0),
                    v
                );
                y.flip::<1024>(i);
                let expected: i32 = y.c[..n]
                    .iter()
                    .enumerate()
                    .map(|(j, a)| tables[j / 64][index][a.unsigned_abs() as usize] as i32)
                    .sum();
                assert_eq!(v.0, expected);
                assert_eq!(v.1, y.quality::<1024>(21).0 <= 21);
                y.flip::<1024>(i);
            }
        }
    }
}
