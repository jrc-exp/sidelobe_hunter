//! Make supervised examples from known completions. Choose the best
//! correct extension under the untrained beam cost at every step. Record
//! the best competing extensions on the same parent, including the best
//! correct extension even if it would be pruned. No search uses the
//! withheld signs at inference.
use super::*;

const SITES: usize = 24;
const D: usize = 108;

fn index(h: f64) -> usize {
    chance::TIMES
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - h).abs().total_cmp(&(b.1 - h).abs()))
        .unwrap()
        .0
}

fn row<const N: usize>(
    s: &State,
    t: i32,
    groups: &[std::sync::Arc<[chance::Table]>; 3],
) -> [i32; D] {
    let mut features = [0i32; D];
    for k in 1..N {
        let c = s.c[k - 1].unsigned_abs() as usize;
        let b = (k - 1) >> 6;
        let band = [0, 1, 2, 2, 3, 3, 4, 5][8 * (k - 1) / N];
        let origin = band + 6 * ((c ^ t as usize) & 1);
        for j in 0..3 {
            let w = groups[j][b].values[c] as i32;
            let a = origin + 36 * j;
            features[a] += w.min(410);
            features[a + 12] += (w.min(2048) - 410).max(0);
            features[a + 24] += (w - 2048).max(0);
        }
    }
    features
}

fn sample<const N: usize>(
    index_row: usize,
    t: i32,
    raw: &str,
    goal: &str,
    bank: &chance::Bank,
    mode: Mode,
    stride: usize,
) -> Vec<i32> {
    let mut exported = Vec::new();
    let y = parse(goal, N);
    let mut s = State::new::<N>(&parse(raw, N));
    let mut fast = long_rank::Scanner::new();
    let mut fixed = [false; MAX];
    let d = (0..N).filter(|&i| s.x[i] != 2 * y[i]).count();
    let mut options = Vec::with_capacity(N);
    for h in (1..=d).rev() {
        let mid = index((h - 1) as f64);
        let mut table = Weights::new(t + 4, 12, t, mode.parity);
        table.groups = Some(bank.get(mid, mode.parity));
        let sparse = unsafe { fast.scan::<N>(&s, &table, t) };
        let mut correct = (i32::MAX, usize::MAX);
        options.clear();
        for (i, &locked) in fixed[..N].iter().enumerate() {
            if locked {
                continue;
            }
            let a = if sparse {
                fast.cost[i]
            } else {
                unsafe { s.cost::<N, true>(i, &table, _mm512_set1_epi8(t as i8)).0 }
            };
            if s.x[i] != 2 * y[i] {
                correct = correct.min((a, i));
            }
            options.push((a, i));
        }
        let pick = correct.1;
        assert!(pick < N);
        if h > 1 && (h == d || (h + index_row) % stride == 0) {
            options.select_nth_unstable(SITES);
            let top = &mut options[..SITES];
            top.sort_unstable();
            let injected = !top.contains(&correct);
            if injected {
                top[SITES - 1] = correct;
            }
            // For training only, inject the best hidden site when none
            // survived. Record this in bit 24 so testing counts a miss.
            let mut positives = i32::from(injected) << SITES;
            for (j, &(_, i)) in top.iter().enumerate() {
                if s.x[i] != 2 * y[i] {
                    positives |= 1 << j;
                }
            }
            let f = chance::TIMES[mid];
            let tables = [index(0.5 * f), mid, index(2. * f)].map(|ix| bank.get(ix, mode.parity));
            exported.extend([index_row as i32, d as i32, h as i32, positives]);
            for &(expected, i) in top.iter() {
                s.flip::<N>(i);
                let v = row::<N>(&s, t, &tables);
                assert_eq!(v[36..72].iter().sum::<i32>(), expected);
                exported.extend(v);
                s.flip::<N>(i);
            }
        }
        s.flip::<N>(pick);
        fixed[pick] = true;
        assert!(s.c[..N].iter().all(|x| x.unsigned_abs() <= 123));
    }
    assert_eq!(&s.signs::<N>()[..N], &y[..N]);
    assert_eq!(s.quality::<N>(t).0, t);
    exported
}

pub(super) fn main<const N: usize>(args: &[String]) {
    // teacher N threshold stride threads input.txt output.bin
    assert_eq!(args.len(), 8);
    let t = args[3].parse().unwrap();
    let stride = args[4].parse::<usize>().unwrap();
    let threads = args[5].parse::<usize>().unwrap();
    assert!(stride > 0 && threads > 0);
    let rows = fs::read_to_string(&args[6]).unwrap();
    let labels: Vec<_> = rows.lines().map(|s| s.split_once(' ').unwrap()).collect();
    let m = Mode::parse("4128_201_5_2");
    let bank = chance::Bank::new::<N>(t, &[("", m)]);
    let mut file = BufWriter::new(fs::File::create_new(&args[7]).unwrap());
    let start = Instant::now();
    let mut total = 0;
    for (n, chunk) in labels.chunks(threads).enumerate() {
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for (k, &(raw, goal)) in chunk.iter().enumerate() {
                let bank = &bank;
                jobs.push(
                    scope
                        .spawn(move || sample::<N>(n * threads + k, t, raw, goal, bank, m, stride)),
                );
            }
            for handle in jobs {
                let v = handle.join().unwrap();
                total += v.len() / (4 + SITES * D);
                for x in v {
                    file.write_all(&x.to_le_bytes()).unwrap();
                }
            }
        });
    }
    file.flush().unwrap();
    println!(
        "N={N} teachers={} examples={total} seconds={:.2}",
        labels.len(),
        start.elapsed().as_secs_f64()
    );
}
