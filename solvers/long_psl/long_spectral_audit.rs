//! Optional diagnostic stream for scripts/long_psl_character.py.
//! No search or extra ranking at runtime unless explicitly requested.
use super::*;
use std::io::{BufWriter, Write};

pub(crate) fn run(args: &[String]) {
    assert_eq!(args.len(), 8, "audit N cap depth price_profile tag input");
    assert!(is_x86_feature_detected!("avx512vl"));
    match args[2].parse().unwrap() {
        1024 => inspect::<1024>(args),
        2048 => inspect::<2048>(args),
        4096 => inspect::<4096>(args),
        8192 => inspect::<8192>(args),
        16384 => inspect::<16384>(args),
        32768 => inspect::<32768>(args),
        65536 => inspect::<65536>(args),
        _ => panic!("audit expects a power of two from 1024 through 65536"),
    }
}

fn inspect<const N: usize>(args: &[String]) {
    let t: i32 = args[3].parse().unwrap();
    let depth: usize = args[4].parse().unwrap();
    let v: usize = args[5].parse().unwrap();
    assert!(matches!(v, 317 | 370) && depth <= horizon(N));
    let text = std::fs::read_to_string(&args[7]).unwrap();
    let mut lines = text.lines();
    let mut s = State::new::<N>(&parse(lines.next().unwrap(), N));
    let order: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(!order.is_empty() && order.len() <= depth);
    let model = init::<N>(t, v);
    let mut locks = [0; MAX / 64];
    let mut dense = long_rank::Scanner::new();
    let mut short = long_rank::Scanner::new();
    let mut fft = spectral::Projector::window(N, &args[6], 0, N);
    let mut buf = BufWriter::with_capacity(2 * 1024 * 1024, std::io::stdout().lock());
    let mut output = vec![0i32; 8 * N];
    for (step, &next) in order.iter().enumerate() {
        let h = depth - step - 1;
        let prices = &model.q[h];
        unsafe {
            dense.wide::<N>(&s, prices, t);
        }
        // Rows 0..6 hold all-site scores, signs, and five prices at
        // C+4,C+2,C,C-2,C-4. Row 7 gives the actual rescored set or -1
        // where the production rule uses an all-site fallback.
        let project =
            step > 0 && h >= 8 && s.full[..N].iter().any(|c| c.unsigned_abs() > t as u16 + 4);
        if project {
            unsafe {
                fft.rank::<N>(&s, prices, &locks, 64, &mut short);
            }
        }
        for i in 0..N {
            let hit = (dense.hit[i / 64] >> (i % 64)) & 1 != 0;
            let locked = (locks[i / 64] >> (i % 64)) & 1 != 0;
            output[i] = if locked {
                i32::MAX
            } else if hit {
                -1
            } else {
                dense.cost[i]
            };
            output[i + N] = (s.x[i] / 2) as i32;
            if i > 0 {
                let c = s.full[i - 1] as i32;
                for j in 0..5 {
                    output[i + (j + 2) * N] = prices[(i - 1) / 64].values
                        [(c + 4 - 2 * j as i32).unsigned_abs() as usize]
                        as i32;
                }
            }
            let retained = short.cost[i] < i32::MAX - 1;
            if project && retained {
                assert!(!locked && !hit && dense.cost[i] == short.cost[i]);
            }
            output[7 * N + i] = if project { retained as i32 } else { -1 };
        }
        // Native x86-64 i32 is little endian. No text conversion or
        // alignment casts are needed by the receiver.
        let bytes = unsafe { std::slice::from_raw_parts(output.as_ptr().cast(), output.len() * 4) };
        buf.write_all(bytes).unwrap();
        assert!(next < N && locks[next / 64] & (1 << (next % 64)) == 0);
        locks[next / 64] |= 1 << (next % 64);
        s.flip::<N>(next);
    }
    buf.flush().unwrap();
    assert_eq!(hex(&s.signs::<N>()[..N]), lines.next().unwrap());
}
