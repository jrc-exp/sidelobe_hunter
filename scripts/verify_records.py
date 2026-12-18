#!/usr/bin/env python3
"""Zero-dependency exact-integer verifier for all 105 MPSL records in records/mpsl_105_records.csv.

Usage:
    python scripts/verify_records.py
    python scripts/verify_records.py --csv records/mpsl_105_records.csv
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def verify_sequence_exact(hx: str, n: int):
    hx = hx.strip().lower()
    expected_chars = (n + 3) // 4
    if len(hx) != expected_chars:
        raise ValueError(f"N={n}: expected {expected_chars} hex chars, got {len(hx)}")
    bits = bin(int(hx, 16))[2:].zfill(expected_chars * 4)
    pad = (4 - (n % 4)) % 4
    if bits[:pad] != "0" * pad:
        raise ValueError(f"N={n}: non-zero MSB padding bits '{bits[:pad]}'")
    s = [1 if ch == "1" else -1 for ch in bits[pad : pad + n]]
    ac = [sum(s[i] * s[i + k] for i in range(n - k)) for k in range(1, n)]
    psl = max(abs(v) for v in ac)
    energy = sum(v * v for v in ac)
    merit = (n * n) / (2.0 * energy)
    db = 20.0 * math.log10(psl / n)
    peaks = sum(1 for v in ac if abs(v) == psl)
    return psl, db, energy, merit, peaks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=ROOT / "records" / "mpsl_105_records.csv")
    args = ap.parse_args()

    t0 = time.perf_counter()
    seen = set()
    by_psl = {}
    with open(args.csv, encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))

    for row in rows:
        n = int(row["n"])
        claimed_psl = int(row["psl"])
        claimed_e = int(row["energy"])
        claimed_peaks = int(row["peaks"])
        hx = row["hex"].strip().lower()

        key = (claimed_psl, n)
        if key in seen:
            raise ValueError(f"Duplicate entry for (PSL={claimed_psl}, N={n})")
        seen.add(key)

        psl, db, energy, merit, peaks = verify_sequence_exact(hx, n)
        if psl != claimed_psl:
            raise ValueError(f"N={n}: PSL mismatch (claimed {claimed_psl}, actual {psl})")
        if energy != claimed_e:
            raise ValueError(f"N={n}: Energy mismatch (claimed {claimed_e}, actual {energy})")
        if peaks != claimed_peaks:
            raise ValueError(f"N={n}: Peak count mismatch (claimed {claimed_peaks}, actual {peaks})")

        by_psl.setdefault(psl, []).append((n, merit))

    dt = time.perf_counter() - t0
    print(f"PASS: Verified all {len(rows)} MPSL records in {dt:.2f}s using exact integer autocorrelation.")
    for psl, items in sorted(by_psl.items()):
        ns = sorted(n for n, _ in items)
        contiguous = ns == list(range(ns[0], ns[-1] + 1))
        gap_note = "contiguous" if contiguous else "sparse milestones"
        best_f = max(f for _, f in items)
        print(f"  PSL={psl:2d}: {len(items):2d} records (N={ns[0]}..{ns[-1]}, {gap_note}, max F={best_f:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
