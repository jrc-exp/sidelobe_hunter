//! Exact linear autocorrelation via one forward transform and one inverse.
//! Every lag magnitude is at most the number of signs, far below P/2.
const P: u32 = 998_244_353;
#[inline]
fn mul(a: u32, b: u32) -> u32 {
    (a as u64 * b as u64 % P as u64) as u32
}
fn pow(mut a: u32, mut e: u32) -> u32 {
    let mut r = 1;
    while e > 0 {
        if e & 1 != 0 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

fn ntt(x: &mut [u32], tw: &[u32]) {
    let n = x.len();
    let shift = usize::BITS - n.trailing_zeros();
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            x.swap(i, j);
        }
    }
    let mut w = 1;
    while w < n {
        for block in x.chunks_exact_mut(2 * w) {
            let (a, b) = block.split_at_mut(w);
            for ((u, v), &g) in a.iter_mut().zip(b).zip(&tw[w..2 * w]) {
                let r = mul(*v, g);
                let s = *u + r;
                let d = *u + P - r;
                *u = if s >= P { s - P } else { s };
                *v = if d >= P { d - P } else { d };
            }
        }
        w *= 2;
    }
}

pub(crate) fn lags(x: &[i8]) -> Vec<i32> {
    assert!(x.len() >= 2 && x.len() <= 1 << 22);
    let n = (2 * x.len() - 1).next_power_of_two();
    assert_eq!((P - 1) as usize % n, 0);
    let mut a = vec![0u32; n];
    for (v, &s) in a.iter_mut().zip(x) {
        *v = match s {
            1 => 1,
            -1 => P - 1,
            0 => 0,
            _ => panic!("non-binary sign"),
        };
    }
    let mut tw = vec![1u32; n];
    let mut w = 1;
    while w < n {
        let root = pow(3, (P - 1) / (2 * w) as u32);
        for j in 1..w {
            tw[w + j] = mul(tw[w + j - 1], root);
        }
        w *= 2;
    }
    ntt(&mut a, &tw);
    a[0] = mul(a[0], a[0]);
    for j in 1..=n / 2 {
        a[j] = mul(a[j], a[n - j]);
        a[n - j] = a[j];
    }
    // The product is even, so the same forward transform gives the
    // unnormalized inverse. Lag zero counts just the non-padding sites.
    ntt(&mut a, &tw);
    let scale = pow(n as u32, P - 2);
    assert_eq!(
        mul(a[0], scale) as usize,
        x.iter().filter(|&&s| s != 0).count()
    );
    a[1..x.len()]
        .iter()
        .map(|&p| {
            let v = mul(p, scale);
            if v > P / 2 {
                v as i32 - P as i32
            } else {
                v as i32
            }
        })
        .collect()
}
#[test]
fn exact_linear_signed_lags() {
    for n in [2usize, 3, 4, 5, 127, 128, 129, 8189, 8192, 8193] {
        let x: Vec<i8> = (0..n)
            .map(|j| {
                if j % 13 == 0 {
                    0
                } else if super::mix(j as u64) & 1 == 1 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        let a = lags(&x);
        for k in 1..n {
            let v: i32 = x[..n - k]
                .iter()
                .zip(&x[k..])
                .map(|(&a, &b)| i32::from(a * b))
                .sum();
            assert_eq!(a[k - 1], v);
        }
    }
}
