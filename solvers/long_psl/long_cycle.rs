//! Paired control for the long PSL study. The search follows Algorithm 2,
//! Brest, Popič, Herzog and Bošković (2024), with supplied initial signs.
//! Cost = sum |C|^p for a random p in 2..=70.
use super::*;

// Each |C| is below 4224. Even 4224 terms of 4224^70 use
// fewer than 14 limbs. These bounds cover excursions outside i8.
const LIMBS: usize = 14;
type Corr = [i16; MAX];
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Wide([u64; LIMBS]); // most significant limb first
impl Wide {
    const ZERO: Self = Self([0; LIMBS]);

    fn accumulate(&mut self, x: Self, m: u64) {
        let mut carry = 0u128;
        for i in (0..LIMBS).rev() {
            carry += x.0[i] as u128 * m as u128 + self.0[i] as u128;
            self.0[i] = carry as u64;
            carry >>= 64;
        }
        assert_eq!(carry, 0);
    }
    fn bits(self) -> usize {
        for (j, &v) in self.0.iter().rev().enumerate().rev() {
            if v != 0 {
                return 64 * j + 64 - v.leading_zeros() as usize;
            }
        }
        0
    }
    fn floor24(self, shift: usize) -> u32 {
        if self.bits() > shift + 24 {
            return 0xff_ffff;
        }
        let p = LIMBS - 1 - shift / 64;
        let s = shift % 64;
        let mut value = self.0[p] >> s;
        if p > 0 && s != 0 {
            value |= self.0[p - 1] << (64 - s);
        }
        value as u32
    }
}

struct Powers {
    exact: Vec<Wide>,
    p: usize,
    table: [[__m512i; 2]; 3],
    cost: Wide,
    shift: usize,
    threshold: u32,
}
impl Powers {
    fn new<const N: usize>(c: &Corr, p: usize) -> Self {
        assert!((2..=70).contains(&p));
        let mut out = Self {
            exact: Vec::with_capacity(160),
            p,
            table: unsafe { [[_mm512_setzero_si512(); 2]; 3] },
            cost: Wide::ZERO,
            shift: usize::MAX,
            threshold: 0,
        };
        out.extend(127);
        let current = out.sum::<N>(c);
        out.update(current);
        out
    }
    fn extend(&mut self, top: usize) {
        for j in self.exact.len()..=top {
            let mut x = Wide::ZERO;
            x.0[LIMBS - 1] = 1;
            for _ in 0..self.p {
                let mut v = Wide::ZERO;
                v.accumulate(x, j as u64);
                x = v;
            }
            self.exact.push(x);
        }
    }
    fn sum<const N: usize>(&mut self, c: &Corr) -> Wide {
        let mut hist = [0u16; MAX + 1];
        let mut top = 0;
        for &v in &c[..N] {
            let i = v.unsigned_abs() as usize;
            hist[i] += 1;
            top = top.max(i);
        }
        if top >= self.exact.len() {
            self.extend(top);
        }
        let mut out = Wide::ZERO;
        for (i, &m) in hist[..=top].iter().enumerate() {
            if m != 0 {
                out.accumulate(self.exact[i], m as u64);
            }
        }
        out
    }
    fn update(&mut self, cost: Wide) {
        self.cost = cost;
        let shift = cost.bits().saturating_sub(24);
        self.threshold = cost.floor24(shift);
        if shift != self.shift {
            self.shift = shift;
            let v: [u32; 128] = std::array::from_fn(|i| self.exact[i].floor24(shift));
            for b in 0..3 {
                self.table[b] = unsafe {
                    std::mem::transmute::<[u8; 128], [__m512i; 2]>(v.map(|a| (a >> (8 * b)) as u8))
                };
            }
        }
    }

    // If the sum of projected terms exceeds floor(cost/2^shift), reject.
    // Smaller projected sums may still lose on the low bits, and equality
    // may still win. Recompute both cases exactly before accepting. Clipping
    // an individual projected term from above is safe for rejection.
    unsafe fn trial<const N: usize>(&self, s: &State, i: usize) -> (i32, bool) {
        let mut z = [_mm512_setzero_si512(); 3];
        let mut peak = _mm512_setzero_si512();
        let neg = 0u64.wrapping_sub((s.x[i] < 0) as u64);
        let one = _mm512_set1_epi8(1);
        for b in (0..N).step_by(64) {
            let c = _mm512_loadu_si512(s.c.as_ptr().add(b).cast());
            let r = _mm512_loadu_si512(s.rev.as_ptr().add(N - i + b).cast());
            let l = _mm512_loadu_si512(s.x.as_ptr().add(i + 1 + b).cast());
            let d = _mm512_add_epi8(r, l);
            let abs = _mm512_abs_epi8(_mm512_mask_add_epi8(_mm512_sub_epi8(c, d), neg, c, d));
            peak = _mm512_max_epu8(peak, abs);
            for j in 0..3 {
                let q = _mm512_permutex2var_epi8(self.table[j][0], abs, self.table[j][1]);
                z[j] = _mm512_dpbusd_epi32(z[j], q, one);
            }
        }
        let pair = _mm512_max_epu8(peak, _mm512_srli_epi32::<16>(peak));
        let four = _mm512_max_epu8(pair, _mm512_srli_epi32::<8>(pair));
        let peak = _mm512_reduce_max_epu32(_mm512_and_si512(four, _mm512_set1_epi32(255)));
        let mut lower = 0u64;
        for j in 0..3 {
            lower += (_mm512_reduce_add_epi32(z[j]) as u64) << (8 * j);
        }
        (peak as i32, lower <= self.threshold as u64)
    }
}

// Track the true i16 lags even when the fast byte mirror wraps.
// Never use the byte scorer if the true parent peak exceeds 123.
// For unusually large initial peaks high_lags also retains a wide
// mirror inside State so even intermediate best values are exact.
fn flip<const N: usize>(s: &mut State, c: &mut Corr, i: usize) {
    let sign = (s.x[i] / 2) as i16;
    for j in 0..N {
        c[j] -= sign * (s.x[i + 1 + j] + s.rev[N - i + j]) as i16;
        s.c[j] = c[j] as i8;
        #[cfg(high_lags)]
        {
            s.full[j] = c[j];
        }
    }
    s.x[i] *= -1;
    s.rev[N - i - 1] *= -1;
}
fn maximum<const N: usize>(c: &Corr) -> i32 {
    c[..N].iter().map(|x| i32::from(x.abs())).max().unwrap()
}

fn solve<const N: usize, const CHECK: bool>(
    init: &State,
    n: usize,
    t: i32,
    budget: usize,
    seed: u64,
) -> Best {
    assert!(N % 64 == 0 && n <= N && N <= MAX);
    let offset = (N - n) / 2;
    let mut s = init.clone();
    #[cfg(not(high_lags))]
    let mut corr = s.c.map(i16::from);
    #[cfg(high_lags)]
    let mut corr = s.full;
    let mut best = Best {
        x: s.signs::<N>(),
        quality: s.quality::<N>(t),
        step: 0,
        tests: 0,
        kicks: 0,
        phase: 0,
        checks: 0,
        nodes: 0,
        rescued: 0,
    };
    let mut rng = Rng(seed);
    let mut powers = Powers::new::<N>(&corr, 2 + rng.pick(69));
    let mut cursor = 3 * n / 4;
    let mut peak = best.quality.0;
    while best.tests < budget {
        let mut moved = false;

        for j in 0..n {
            if best.tests == budget {
                break;
            }
            let f = (cursor + j) % n;
            let site = offset + f;
            best.tests += 1;
            let (next, maybe) = if peak <= 123 {
                unsafe { powers.trial::<N>(&s, site) }
            } else {
                flip::<N>(&mut s, &mut corr, site);
                let next = maximum::<N>(&corr);
                flip::<N>(&mut s, &mut corr, site);
                (next, true)
            };
            let improvement = next < best.quality.0;
            if !maybe && !improvement && !CHECK {
                continue;
            }
            flip::<N>(&mut s, &mut corr, site);
            if CHECK {
                assert_eq!(maximum::<N>(&corr), next);
                assert!(maybe || powers.sum::<N>(&corr) >= powers.cost);
            }
            if improvement {
                best.offer::<N>(&s, s.quality::<N>(t), best.tests, 0);
                // The published inner loop reads the updated cursor even
                // when the strict PSL improvement is undone on cost.
                cursor = f;
            }
            if maybe {
                let cost = powers.sum::<N>(&corr);
                if cost < powers.cost {
                    powers.update(cost);
                    cursor = f;
                    peak = next;
                    moved = true;
                    break;
                }
            }
            flip::<N>(&mut s, &mut corr, site);
        }
        if !moved && best.tests < budget {
            for _ in 0..1 + rng.pick(2) {
                flip::<N>(&mut s, &mut corr, offset + rng.pick(n));
                peak = maximum::<N>(&corr);
            }
            best.tests += 1;
            best.kicks += 1;
            powers = Powers::new::<N>(&corr, 2 + rng.pick(69));
            if peak < best.quality.0 {
                best.offer::<N>(&s, s.quality::<N>(t), best.tests, 0);
            }
        }
    }
    best
}

fn batch<const N: usize>(args: &[String], n: usize) {
    let t = args[3].parse::<i32>().unwrap();
    let sweeps = args[4].parse::<usize>().unwrap();
    let workers = args[5].parse::<usize>().unwrap();
    assert!((1..=100).contains(&t) && sweeps > 0 && workers > 0);
    let data = fs::read_to_string(&args[6]).unwrap();
    let jobs: Vec<_> = data
        .lines()
        .map(|row| {
            let mut fields = row.split_whitespace();
            let seed = fields.next().unwrap().parse::<u64>().unwrap();
            let tag = fields.next().unwrap();
            let x = odd::parse_window::<N>(fields.next().unwrap(), n);
            assert!(fields.next().is_none());
            (seed, tag, x, State::new::<N>(&x))
        })
        .collect();
    assert!(!jobs.is_empty());
    let mut out = BufWriter::new(fs::File::create_new(&args[7]).unwrap());
    writeln!(
        out,
        "n,target,start,mode,seed,trial,psl,peaks,v,e,d,step,tests,kicks,seconds,phase,hex"
    )
    .unwrap();
    let out = Mutex::new(out);
    let work = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let job=work.fetch_add(1,Ordering::Relaxed);
                    let Some((seed,tag,raw,s))=jobs.get(job) else {break;};
                    let begin=Instant::now();
                    let best=solve::<N,false>(s,n,t,sweeps*n,*seed);
                    let seconds=begin.elapsed().as_secs_f64();
                    let (psl,pk,v,e)=best.quality;
                    let off=(N-n)/2;
                    let y=&best.x[off..off+n];
                    let h=odd::encode(y);
                    let dist=y.iter().zip(&raw[off..off+n]).filter(|(a,b)|a!=b).count();
                    let c=direct(y);
                    assert_eq!(psl,c.iter().map(|u|u.abs()).max().unwrap());
                    assert_eq!(e,c.iter().map(|u|u*u).sum::<i32>());
                    assert_eq!(best.tests,sweeps*n);
                    writeln!(out.lock().unwrap(),"{n},{t},{tag},cycle,{seed},0,{psl},{pk},{v},{e},{dist},{},{},{},{seconds:.6},0,{h}",best.step,best.tests,best.kicks).unwrap();
                }
            });
        }
    });
    out.into_inner().unwrap().flush().unwrap();
    println!(
        "length {n}, {} cyclic controls, {:.3} s",
        jobs.len(),
        start.elapsed().as_secs_f64()
    );
}

pub(super) fn run(args: &[String]) {
    assert_eq!(args.len(), 8, "cycle N T sweeps threads inputs output");
    let n = args[2].parse::<usize>().unwrap();
    match n {
        897..=1024 => batch::<1024>(args, n),
        1025..=1151 => batch::<1152>(args, n),
        1921..=2048 => batch::<2048>(args, n),
        2049..=2175 => batch::<2176>(args, n),
        3969..=4096 => batch::<4096>(args, n),
        4097..=4223 => batch::<4224>(args, n),
        _ => panic!("unexpected control length"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_and_floors() {
        let mut c = [0; MAX];
        for j in 0..128 {
            c[j] = j as i16;
        }
        for p in [2, 3, 7, 10, 16] {
            let tab = Powers::new::<128>(&c, p);
            let mut total = 0u128;
            for i in 0..128 {
                let w = (i as u128).pow(p as u32);
                total += w;
                let a = tab.exact[i];
                assert_eq!(((a.0[LIMBS - 2] as u128) << 64) + a.0[LIMBS - 1] as u128, w);
                for shift in 0..127 {
                    assert_eq!(a.floor24(shift), (w >> shift).min(0xff_ffff) as u32);
                }
            }
            assert_eq!(
                (tab.cost.0[LIMBS - 2] as u128) << 64 | tab.cost.0[LIMBS - 1] as u128,
                total
            );
        }
        let large = Powers::new::<MAX>(&[127; MAX], 70);
        assert_eq!(large.cost.bits(), 502);
        let larger = Powers::new::<MAX>(&[MAX as i16; MAX], 70);
        assert_eq!(larger.cost.bits(), 856);
    }

    #[test]
    fn rejects_and_cursor_paths() {
        for n in [129, 195, 255] {
            let mut x = [0; MAX];
            for j in 0..n {
                x[(256 - n) / 2 + j] = if mix((j + n) as u64) & 1 == 0 { 1 } else { -1 };
            }
            let state = State::new::<256>(&x);
            for seed in [0, 12, 205] {
                let a = solve::<256, true>(&state, n, 11, 42 * n, seed);
                let b = solve::<256, false>(&state, n, 11, 42 * n, seed);
                assert_eq!(a.x, b.x);
                assert_eq!((a.tests, a.kicks, a.step), (42 * n, b.kicks, b.step));
            }
        }
    }
}
