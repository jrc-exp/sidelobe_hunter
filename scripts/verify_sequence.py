#!/usr/bin/env python3
"""Exact O(N^2) integer verifier for binary aperiodic autocorrelation (PSL, Energy, Merit Factor)."""
import argparse
import json
import math
from collections import Counter


def hex_to_bits(hex_str: str, n: int) -> list[int]:
    h = hex_str.strip().lower().replace(" ", "").replace("0x", "")
    val = int(h, 16)
    bits = [(val >> (n - 1 - i)) & 1 for i in range(n)]
    return [1 if b else -1 for b in bits]


def bits_to_hex(seq: list[int]) -> str:
    n = len(seq)
    val = 0
    for s in seq:
        val = (val << 1) | (1 if s > 0 else 0)
    width = (n + 3) // 4
    return f"{val:0{width}x}"


def autocorr(seq: list[int]) -> list[int]:
    n = len(seq)
    c = []
    for k in range(1, n):
        s = 0
        for i in range(n - k):
            s += seq[i] * seq[i + k]
        c.append(s)
    return c


def analyze(seq: list[int], target: int | None = None) -> dict:
    n = len(seq)
    c = autocorr(seq)
    abs_c = [abs(x) for x in c]
    psl = max(abs_c)
    energy = sum(x * x for x in c)
    merit = (n * n) / (2.0 * energy) if energy > 0 else float("inf")
    psl_db = 20.0 * math.log10(psl / n) if psl > 0 else -999.0
    hist = dict(sorted(Counter(abs_c).items()))
    t = target if target is not None else max(1, psl - 1)
    violations = sum(1 for x in abs_c if x > t)
    viol_lags = [(k + 1, c[k]) for k in range(len(c)) if abs(c[k]) > t]
    return {
        "n": n,
        "hex": bits_to_hex(seq),
        "psl": psl,
        "psl_db": round(psl_db, 4),
        "energy": energy,
        "merit_factor": round(merit, 6),
        "target": t,
        "violations_above_target": violations,
        "violating_lags": viol_lags[:20],
        "abs_lag_histogram": hist,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--hex", type=str, required=True)
    p.add_argument("--target", type=int, default=None)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    seq = hex_to_bits(args.hex, args.n)
    res = analyze(seq, args.target)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"N={res['n']} | hex={res['hex']}")
        print(
            f"PSL={res['psl']} ({res['psl_db']:.2f} dB) | "
            f"Energy={res['energy']} | Merit F={res['merit_factor']:.4f} | "
            f"Lags>{res['target']}: {res['violations_above_target']}"
        )
        print(f"Histogram |C_k|: {res['abs_lag_histogram']}")
        if res["violating_lags"]:
            print(f"Top violating lags (k, C_k): {res['violating_lags'][:12]}")


if __name__ == "__main__":
    main()
