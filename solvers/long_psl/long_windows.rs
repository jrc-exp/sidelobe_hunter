//! Exact local test over a moving window. A shift d retains N-|d| source
//! sites. Try both signs at every incoming position, flip up to R retained
//! sites, and collect the first witness per center. On a miss all those
//! assignments have been excluded. Build cpu_saw_ball.rs with --cfg long_ball.
//! For the 129..256 band use --cfg short_windows instead.
//! Add --cfg catalog to enable the catalog command. At shift zero it writes
//! every hit on every shell, including a valid center at distance zero.
use super::*;
use std::{
    fs,
    io::{BufWriter, Write},
};

fn change(x: &[i8], c: &Corr, forward: bool, new: i8) -> (Vec<i8>, Corr) {
    let n = x.len();
    let mut y = x.to_vec();
    let mut v = [0; W];
    if forward {
        y.copy_within(1..n, 0);
        y[n - 1] = new;
        for k in 1..n {
            v[k - 1] = c[k - 1] + new * x[n - k] - x[0] * x[k];
        }
    } else {
        y.copy_within(0..n - 1, 1);
        y[0] = new;
        for k in 1..n {
            v[k - 1] = c[k - 1] + new * x[k - 1] - x[n - 1] * x[n - 1 - k];
        }
    }
    (y, v)
}

fn retained(n: usize, d: i32) -> Set {
    let mut live = [0; W / 64];
    for i in (-d).max(0) as usize..n - d.max(0) as usize {
        live[i / 64] |= 1u64 << (i % 64);
    }
    live
}

type Witness = (i32, usize, Vec<i8>);
struct Walk {
    t: i32,
    radius: usize,
    shift: i32,
    nodes: u64,
    windows: u64,
}

impl Walk {
    fn visit<const B: usize>(&mut self, x: &[i8], c: &Corr, d: i32) -> Option<Witness> {
        self.windows += 1;
        if c[..x.len() - 1].iter().all(|a| (*a as i32).abs() <= self.t) {
            return Some((d, 0, x.to_vec()));
        }
        let live = retained(x.len(), d);
        let mut s = State::from_signs(x);
        let mut stats = Stats::default();
        for r in 1..=self.radius {
            unsafe {
                s.search::<B>(c, live, self.t, r, &mut stats);
            }
            if let Some(y) = stats.solution {
                self.nodes += stats.nodes.iter().sum::<u64>();
                return Some((d, r, y));
            }
        }
        self.nodes += stats.nodes.iter().sum::<u64>();
        if d.abs() < self.shift {
            for dir in [1, -1] {
                if d * dir < 0 {
                    continue;
                }
                for sign in [-1, 1] {
                    let (z, cc) = change(x, c, dir == 1, sign);
                    if let Some(w) = self.visit::<B>(&z, &cc, d + dir) {
                        return Some(w);
                    }
                }
            }
        }
        None
    }
    #[cfg(catalog)]
    fn collect<const B: usize>(&mut self, x: &[i8]) -> Vec<Witness> {
        assert!(self.shift == 0 && x.len() <= B * 64 && B <= W / 64);
        self.windows += 1;
        let (mut s, c) = State::new(x, self.radius);
        let live = retained(x.len(), 0);
        let mut found = Vec::new();
        if c[..x.len() - 1].iter().all(|a| (*a as i32).abs() <= self.t) {
            found.push((0, 0, x.to_vec()));
        }
        for r in 1..=self.radius {
            let mut stats = Stats::default();
            unsafe {
                s.search::<B>(&c, live, self.t, r, &mut stats);
            }
            self.nodes += stats.nodes.iter().sum::<u64>();
            assert_eq!(stats.all.len() as u64, stats.hits);
            for y in stats.all {
                assert_eq!(r, overlap(x, &y, 0));
                found.push((0, r, y));
            }
        }
        found
    }
    fn solve<const B: usize>(&mut self, x: &[i8]) -> Option<Witness> {
        assert!(x.len() <= B * 64 && B <= W / 64 && self.shift < x.len() as i32);
        let (_, c) = State::new(x, 0);
        let margin = 4 * self.radius as i32 + 2 * self.shift;
        if c[..x.len()]
            .iter()
            .any(|a| (*a as i32).abs() + margin > 127)
        {
            // Even a full-strength change at every edit and every
            // window shift cannot bring this lag within the target.
            assert!(
                c[..x.len()]
                    .iter()
                    .any(|a| (*a as i32).abs() > self.t + margin),
                "insufficient byte headroom for this radius and shift"
            );
            return None;
        }
        let a = self.visit::<B>(x, &c, 0);
        if let Some((d, r, y)) = &a {
            assert_eq!(*r, overlap(x, y, *d));
            assert!(direct(y).iter().all(|z| z.abs() <= self.t));
        }
        a
    }
}

fn overlap(x: &[i8], y: &[i8], d: i32) -> usize {
    (0..x.len())
        .filter(|&i| {
            let j = (i as i32 + d) as usize;
            j < x.len() && x[j] != y[i]
        })
        .count()
}

#[cfg(pair_catch)]
pub(crate) fn rescue(
    x: &[i8],
    c: &Corr,
    t: i32,
    shift: i32,
    radius: usize,
) -> (Option<Witness>, u64) {
    let mut walk = Walk {
        t,
        radius,
        shift,
        nodes: 0,
        windows: 0,
    };
    let y = match x.len() {
        1024 => walk.visit::<16>(x, c, 0),
        2048 => walk.visit::<32>(x, c, 0),
        4096 => walk.visit::<64>(x, c, 0),
        _ => unreachable!(),
    };
    (y, walk.nodes)
}

pub(super) fn main(args: &[String]) {
    assert_eq!(
        args.len(),
        9,
        "windows N T radius shift threads starts.txt new.csv"
    );
    assert!(is_x86_feature_detected!("avx512bw"));
    let n = args[2].parse::<usize>().unwrap();
    let t = args[3].parse::<i32>().unwrap();
    let radius = args[4].parse::<usize>().unwrap();
    let shift = args[5].parse::<i32>().unwrap();
    let workers = args[6].parse::<usize>().unwrap();
    let enumerate = args[1] == "catalog";
    assert!(
        !enumerate || cfg!(catalog) && shift == 0,
        "catalog requires --cfg catalog and zero shift"
    );
    assert!((1..=50).contains(&t) && radius <= MAX_R && (0..=12).contains(&shift) && workers > 0);
    let rows: Vec<_> = fs::read_to_string(&args[7])
        .unwrap()
        .lines()
        .filter(|a| !a.is_empty() && !a.starts_with('#'))
        .map(|a| {
            let (tag, h) = a.split_once(' ').unwrap();
            assert_eq!(n.div_ceil(4), h.len());
            (tag.to_owned(), parse(n, h))
        })
        .collect();
    assert!(!rows.is_empty());
    let mut file = BufWriter::new(fs::File::create_new(&args[8]).unwrap());
    writeln!(
        file,
        "n,target,start,mode,seed,trial,psl,peaks,v,e,d,step,tests,kicks,seconds,phase,hex"
    )
    .unwrap();
    let total = Mutex::new((file, 0usize, 0u64, 0u64));
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(||loop{
                let job=next.fetch_add(1,Ordering::Relaxed);
                if job>=rows.len() {break;}
                let (tag,x)=&rows[job];
                let now=Instant::now();
                let mut walk=Walk{t,radius,shift,nodes:0,windows:0};
                let witnesses: Vec<Witness> = if enumerate {
                    #[cfg(catalog)]
                    match n {
                        #[cfg(short_windows)]
                        129..=256 => walk.collect::<4>(x),
                        #[cfg(long_ball)]
                        1024 => walk.collect::<16>(x),
                        #[cfg(long_ball)]
                        2048 => walk.collect::<32>(x),
                        #[cfg(long_ball)]
                        4096 => walk.collect::<64>(x),
                        _ => unreachable!(),
                    }
                    #[cfg(not(catalog))]
                    unreachable!()
                } else {
                    match n {
                        #[cfg(short_windows)]
                        129..=256=>walk.solve::<4>(x),
                        #[cfg(long_ball)]
                        1024=>walk.solve::<16>(x),
                        #[cfg(long_ball)]
                        2048=>walk.solve::<32>(x),
                        #[cfg(long_ball)]
                        4096=>walk.solve::<64>(x),
                        _=>panic!("unsupported length"),
                    }.into_iter().collect()
                };
                let sec=now.elapsed().as_secs_f64();
                let mut result=total.lock().unwrap();
                result.2+=walk.nodes;
                result.3+=walk.windows;
                for (d,r,y) in witnesses {
                    let c=direct(&y);
                    let p=c.iter().map(|a|a.abs()).max().unwrap();
                    let pk=c.iter().filter(|a|a.abs()==p).count();
                    let e=c.iter().map(|a|a*a).sum::<i32>();
                    let dist=overlap(x,&y,0);
                    let method = if enumerate { "catalog" } else { "windows" };
                    writeln!(result.0,"{n},{t},{tag},{method}{radius}_{shift},{job},0,{p},{pk},0,{e},{dist},{r},{},0,{sec:.6},{d},{}",walk.nodes,encode(&y)).unwrap();
                    result.0.flush().unwrap();
                    result.1+=1;
                    if result.1<=4 {println!("N={n} row={job} shift={d} flips={r} PSL={p} E={e}");}
                }
            });
        }
    });
    let (mut file, hits, nodes, windows) = total.into_inner().unwrap();
    file.flush().unwrap();
    let label = if enumerate {
        "solutions"
    } else {
        "hit_centers"
    };
    println!("N={n} T={t} R={radius} S={shift} centers={} {label}={hits} windows={windows} nodes={nodes} elapsed={:.3}s",rows.len(),start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(catalog)]
    #[test]
    fn collect_all_distances() {
        let n = 10;
        let mut seed = 832u64;
        for _ in 0..12 {
            let x: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(0x2545F4914F6CDD1D).wrapping_add(1);
                    if seed >> 63 == 0 {
                        -1
                    } else {
                        1
                    }
                })
                .collect();
            for t in 2..=5 {
                let mut walk = Walk {
                    t,
                    radius: 4,
                    shift: 0,
                    nodes: 0,
                    windows: 0,
                };
                let mut got = walk.collect::<1>(&x);
                let mut expected = Vec::new();
                for mask in 0u32..1 << n {
                    let r = mask.count_ones() as usize;
                    if r > walk.radius {
                        continue;
                    }
                    let y: Vec<_> = x
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| if mask >> i & 1 == 0 { v } else { -v })
                        .collect();
                    if direct(&y).iter().all(|v| v.abs() <= t) {
                        expected.push((0, r, y));
                    }
                }
                got.sort();
                expected.sort();
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn moving_oracle() {
        for n in [6, 7, 9, 11] {
            let mut seed = 691u64;
            for _ in 0..14 {
                let x: Vec<_> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(0x2545F4914F6CDD1D).wrapping_add(1);
                        if seed >> 63 == 0 {
                            -1
                        } else {
                            1
                        }
                    })
                    .collect();
                let mut table = [[i32::MAX; 3]; 3];
                for bits in 0..1 << n {
                    let y: Vec<_> = (0..n)
                        .map(|i| if bits >> i & 1 != 0 { 1 } else { -1 })
                        .collect();
                    let p = direct(&y).iter().map(|a| a.abs()).max().unwrap();
                    for d in -2i32..=2 {
                        let j = overlap(&x, &y, d);
                        for a in &mut table[d.unsigned_abs() as usize..] {
                            for k in j..=2 {
                                a[k] = a[k].min(p);
                            }
                        }
                    }
                }
                for (s, line) in table.iter().enumerate() {
                    for (r, &min) in line.iter().enumerate() {
                        for t in 1..=4 {
                            let mut walk = Walk {
                                t,
                                radius: r,
                                shift: s as i32,
                                nodes: 0,
                                windows: 0,
                            };
                            let got = walk.solve::<1>(&x);
                            assert_eq!(got.is_some(), min <= t);
                            if got.is_none() {
                                assert_eq!(walk.windows, (4 << s) - 3);
                            }
                        }
                    }
                }
            }
        }
    }
}
