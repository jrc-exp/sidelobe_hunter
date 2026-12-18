//! Optional score for starts with a repeated prefix of length d.
//! This is a ranking heuristic. A sign change in either end can fix
//! one of the d products at lag N-d. A change in the middle cannot.
//! The quota score counts a restricted class of completions exactly.
//! Do not prune by it, as other completions may also be feasible.
use super::*;

pub(super) struct Repeat {
    pub(super) d: usize,
    pub(super) eighths: usize,
    pub(super) power: usize,
}

impl Repeat {
    pub(super) fn detect<const N: usize>(
        s: &State,
        mode: Mode,
        t: i32,
        depth: usize,
    ) -> Option<Self> {
        if !(249..=251).contains(&mode.power) {
            return None;
        }
        // C(N-d)=d iff x[0..d] and x[N-d..N] are equal. Inspect the
        // actual signs through the correlations, independently of the tag.
        let d = (1..=119.min(N / 4))
            .rev()
            .find(|&j| s.c[N - j - 1] as i32 == j as i32)
            .expect("overlap mode requires a repeated prefix of length 1..119");
        let required = ((d as i32 - t + 1) / 2).max(0) as usize;
        let eighths = if mode.power == 249 {
            0
        } else {
            ((8 * required + depth / 2) / depth).min(8)
        };
        Some(Self {
            d,
            eighths,
            power: mode.power,
        })
    }

    pub(super) fn active(&self, h: usize) -> bool {
        self.power == 249 || h >= 12
    }

    pub(super) fn adjustments<const N: usize>(
        &self,
        s: &State,
        played: &[u64],
        step: usize,
        h: usize,
        t: i32,
        w: &Weights,
    ) -> Corrections {
        let d = self.d;
        let p = N - d;
        let curr = s.c[p - 1] as i32;
        let split = ((d as i32 - curr) / 2) as usize;
        let used = |i: usize| (played[i / 64] >> (i % 64)) & 1 != 0;
        let fresh = (0..d).filter(|&i| !used(i) && !used(i + p)).count();
        let old = &w.groups.as_ref().unwrap()[(p - 1) / 64].values;
        let weight = match self.power {
            249 => 1.,
            250 => 0.75,
            251 => 0.5,
            _ => unreachable!(),
        };
        let delta = std::array::from_fn(|j| {
            // j=0 opens a pair, j=1 is interior, j=2 closes a split
            // pair. Unavailable cases are immaterial to the selection.
            let f = fresh.saturating_sub(usize::from(j == 0));
            let b = (split + 1).saturating_sub(j);
            let estimate = price(N - step, h, f, b, t, d);
            let previous = old[(curr + 2 * j as i32 - 2).unsigned_abs() as usize];
            (estimate as f64 * weight).round() as i32 - previous as i32
        });
        Corrections { d, delta }
    }
}

pub(super) struct Corrections {
    d: usize,
    delta: [i32; 3],
}
impl Corrections {
    pub(super) fn at<const N: usize>(&self, s: &State, i: usize) -> i32 {
        let p = N - self.d;
        let j = if i < self.d {
            p + i
        } else if i >= p {
            i - p
        } else {
            return self.delta[1];
        };
        if s.x[i] == s.x[j] {
            self.delta[0]
        } else {
            self.delta[2]
        }
    }
    pub(super) fn add<const N: usize>(&self, s: &State, scores: &mut [i32; MAX]) {
        let p = N - self.d;
        for v in &mut scores[self.d..p] {
            *v += self.delta[1];
        }
        for i in 0..self.d {
            let change = self.at::<N>(s, i);
            scores[i] += change;
            scores[p + i] += change;
        }
    }
}

// n positions are still available. A restricted completion uses j single
// flips on fresh pairs, with 2 choices of orientation each, and h-j flips
// among n-2f-b interior sites. No second flips on split pairs or doubles
// on fresh pairs. The resulting lag is d-2(b+j). Sum the admissible terms
// C(f,j) 2^j C(n-2f-b,h-j) / C(n,h) by their successive ratios.
fn fraction(n: usize, h: usize, f: usize, b: usize, t: i32, d: usize) -> f64 {
    let inside = n - 2 * f - b;
    assert!(inside >= h);
    let mut prob = 1.;
    for i in 0..h {
        prob *= (inside - i) as f64 / (n - i) as f64;
    }
    let mut total = 0.;
    for j in 0..=h.min(f) {
        if (d as i32 - 2 * (b + j) as i32).abs() <= t {
            total += prob;
        }
        prob *= 2. * (f - j) as f64 * (h - j) as f64 / ((j + 1) * (inside + j + 1 - h)) as f64;
    }
    total
}

fn price(n: usize, h: usize, f: usize, b: usize, t: i32, d: usize) -> i32 {
    let need = ((d as i32 - 2 * b as i32 - t + 1) / 2).max(0) as usize;
    if h < need || f < need {
        // Keep a gradient even when the selected depth is too short.
        return 400000 + 50000 * need.saturating_sub(h.min(f)) as i32;
    }
    let prob = fraction(n, h, f, b, t, d);
    (-prob.clamp(1e-180, 1.).ln() * 2048.).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricted_count_agrees_with_all_subsets() {
        for f in 0..=3 {
            for b in 0..=2 {
                let d = f + b + 1;
                let n = 2 * f + b + 5;
                for h in 0..=5 {
                    for t in 1..=5 {
                        let mut good = 0;
                        let mut all = 0;
                        for mask in 0usize..1 << n {
                            if mask.count_ones() as usize != h {
                                continue;
                            }
                            all += 1;
                            let mut c = d as i32 - 2 * b as i32;
                            let mut valid = (mask >> (2 * f)) & ((1 << b) - 1) == 0;
                            for i in 0..f {
                                match (mask >> (2 * i)) & 3 {
                                    3 => valid = false,
                                    1 | 2 => c -= 2,
                                    _ => (),
                                }
                            }
                            if valid && c.abs() <= t {
                                good += 1;
                            }
                        }
                        let x = fraction(n, h, f, b, t, d);
                        assert!((x - good as f64 / all as f64).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn repeat_price_for_each_kind_of_edit() {
        const N: usize = 1024;
        const P: usize = 983;
        let mut x = [1; MAX];
        for i in 0..N {
            x[i] = if mix((i % P) as u64) & 1 == 0 { 1 } else { -1 };
        }
        let mut s = State::new::<N>(&x);
        let mode = Mode::parse("57376_251_5_2");
        let r = Repeat::detect::<N>(&s, mode, 21, 24).unwrap();
        assert_eq!(r.d, N - P);
        let mut edits = [0u64; MAX / 64];
        for i in [0, P, 7, 800, 3, P + 22] {
            edits[i / 64] |= 1u64 << (i % 64);
            s.flip::<N>(i);
        }
        let bank = chance::Bank::new::<N>(21, &[("", mode)]);
        let mut table = Weights::new(25, 12, 21, 5);
        table.groups = Some(bank.get(7, 5));
        let adj = r.adjustments::<N>(&s, &edits, 7, 17, 21, &table);
        let mut a = [0; MAX];
        adj.add::<N>(&s, &mut a);
        for i in 0..N {
            assert_eq!(adj.at::<N>(&s, i), a[i]);
            if edits[i / 64] >> (i % 64) & 1 != 0 {
                continue;
            }
            s.flip::<N>(i);
            let f = (0..N - P)
                .filter(|&j| s.x[j] == 2 * x[j] && s.x[j + P] == 2 * x[j + P])
                .count();
            let b = (0..N - P).filter(|&j| s.x[j] != s.x[j + P]).count();
            let new = price(N - 7, 17, f, b, 21, N - P);
            let old = table.groups.as_ref().unwrap()[(P - 1) / 64].values
                [s.c[P - 1].unsigned_abs() as usize];
            assert_eq!(a[i] + old as i32, (new + 1) / 2);
            s.flip::<N>(i);
        }
    }
}
