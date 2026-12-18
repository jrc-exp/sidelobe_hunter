//! Candidate prices trained on the strongest competing edits. Use the
//! other length's weights. Rates are in hundredths for each of three
//! time scales, three price segments, two parity classes and six lag bands.
use super::*;

const FROM_2048: [u32; 108] = [
    20, 20, 31, 22, 23, 14, 15, 25, 30, 31, 13, 9, 10, 11, 16, 11, 14, 0, 15, 13, 15, 10, 13, 5,
    10, 17, 13, 8, 5, 13, 15, 15, 12, 11, 2, 0, 29, 30, 40, 41, 44, 26, 19, 34, 33, 28, 28, 18, 20,
    23, 26, 25, 12, 0, 21, 19, 20, 20, 17, 7, 7, 10, 18, 11, 14, 9, 11, 11, 22, 16, 10, 0, 45, 33,
    56, 106, 79, 34, 27, 25, 32, 63, 51, 28, 30, 35, 29, 25, 20, 7, 28, 23, 30, 22, 11, 8, 6, 9,
    14, 12, 8, 4, 7, 9, 15, 8, 14, 0,
];
const FROM_4096: [u32; 108] = [
    20, 18, 29, 27, 25, 24, 15, 19, 27, 20, 17, 16, 8, 4, 9, 5, 5, 3, 9, 9, 14, 9, 5, 1, 7, 4, 4,
    0, 0, 0, 9, 4, 7, 0, 0, 0, 30, 30, 39, 37, 41, 33, 23, 24, 36, 27, 27, 19, 17, 19, 23, 21, 13,
    12, 15, 12, 14, 15, 11, 9, 8, 11, 17, 7, 9, 3, 9, 15, 19, 14, 1, 0, 53, 55, 61, 75, 67, 41, 39,
    35, 42, 51, 37, 21, 29, 29, 27, 21, 25, 19, 21, 28, 22, 16, 21, 12, 5, 11, 15, 13, 9, 2, 6, 11,
    12, 13, 8, 0,
];

pub(super) fn fitted<const N: usize>(groups: &[Arc<[Table]>], t: i32) -> Vec<Arc<[Table]>> {
    let slopes = if N == 2048 { &FROM_4096 } else { &FROM_2048 };
    let nearest = |h: f64| {
        TIMES
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - h).abs().total_cmp(&(b.1 - h).abs()))
            .unwrap()
            .0
    };
    TIMES
        .iter()
        .enumerate()
        .map(|(j, &f)| {
            let rows = [nearest(f * 0.5), j, nearest(f * 2.)];
            let tables: Vec<Table> = (0..N / 64)
                .map(|b| {
                    let band = [0, 1, 2, 2, 3, 3, 4, 5][8 * 64 * b / N];
                    let values = std::array::from_fn(|c| {
                        let mut cost = 0;
                        let start = band + 6 * ((c ^ (t as usize)) & 1);
                        for (v, &r) in rows.iter().enumerate() {
                            let a = groups[r][b].values[c] as u32;
                            let k = start + 36 * v;
                            cost += a.min(410) * slopes[k]
                                + (a.min(2048) - a.min(410)) * slopes[k + 12]
                                + a.saturating_sub(2048) * slopes[k + 24];
                        }
                        ((cost + 50) / 100).min(65535) as u16
                    });
                    Table::pack(values)
                })
                .collect();
            Arc::from(tables)
        })
        .collect()
}
