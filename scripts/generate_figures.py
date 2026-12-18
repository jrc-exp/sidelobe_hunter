#!/usr/bin/env python3
"""Generate publication-grade compute-scaling and frontier figures for docs/figures/.

Reproducible from records/mpsl_105_records.csv, records/long_psl_records.csv,
and the measured T-evaluation cost table recorded during the 2026 campaign.

Usage:
    python scripts/generate_figures.py
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Measured T-evaluation cost per solved (psl, n) across PSL=5..10 (99 lengths, several engine versions)
# Plus right-censored open frontier probes (status=0)
MEASURED_T = {
    5: {
        106: (1.363, 1), 107: (1.256, 1), 108: (2.067, 1), 109: (2.197, 1),
        110: (11.025, 1), 111: (7.740, 1), 112: (2.799, 1), 113: (1.343, 1),
        114: (57.829, 1), 115: (300.278, 1), 116: (172.809, 1), 117: (273.900, 1),
        118: (131.445, 0),
    },
    6: {
        135: (1.415, 1), 136: (1.873, 1), 137: (0.766, 1), 138: (28.677, 1),
        139: (2.039, 1), 140: (3.547, 1), 141: (86.685, 1), 142: (492.305, 1),
        143: (82.582, 1), 144: (11.899, 1), 145: (1018.0, 1),
    },
    7: {
        164: (0.229, 1), 165: (0.211, 1), 166: (2.433, 1), 167: (5.642, 1),
        168: (3.748, 1), 169: (42.665, 1), 170: (19.116, 1), 171: (66.069, 1),
        172: (13.210, 1), 173: (45.280, 1), 174: (509.926, 1), 175: (198.009, 1),
        176: (245.0, 1),
    },
    8: {
        196: (0.036, 1), 197: (0.415, 1), 198: (0.141, 1), 199: (0.526, 1),
        200: (6.224, 1), 201: (6.728, 1), 202: (1.017, 1), 203: (16.318, 1),
        204: (7.919, 1), 205: (14.878, 1), 206: (21.245, 1), 207: (43.211, 1),
        208: (67.050, 1), 209: (69.018, 1), 210: (324.318, 1), 211: (223.209, 1),
        212: (286.0, 1),
    },
    9: {
        234: (0.450, 1), 235: (0.850, 1), 236: (0.710, 1), 237: (1.150, 1),
        238: (2.555, 1), 239: (3.565, 1), 240: (0.153, 1), 241: (3.442, 1),
        242: (11.495, 1), 243: (5.892, 1), 244: (2.190, 1), 245: (39.330, 1),
        246: (1.810, 1), 247: (112.010, 1), 248: (339.008, 1), 249: (209.930, 1),
        250: (43.027, 1), 251: (742.759, 1), 252: (293.828, 1), 253: (2120.0, 1),
        254: (4320.0, 1), 255: (503.155, 1), 256: (1934.802, 1),
        257: (295.2, 0), 258: (81.0, 0),
    },
    10: {
        272: (0.179, 1), 273: (0.444, 1), 274: (0.359, 1), 275: (0.247, 1),
        276: (1.944, 1), 277: (0.408, 1), 278: (0.784, 1), 279: (5.628, 1),
        280: (0.992, 1), 281: (14.841, 1), 282: (2.156, 1), 283: (5.111, 1),
        284: (5.660, 1), 285: (14.989, 1), 286: (14.650, 1), 287: (32.511, 1),
        288: (16.930, 1), 289: (63.014, 1), 290: (110.220, 1), 291: (312.0, 1),
        292: (148.0, 1), 293: (1960.0, 1), 294: (495.0, 1),
    },
}

# Longest published length at each PSL: proven for 1..4, best known (Nunn & Coxson 2008; 2021 tables) for 5..10.
# No complete published table exists past 300, so PSL 11..13 are left out.
LIT_2021 = {1: 13, 2: 28, 3: 51, 4: 82, 5: 105, 6: 134, 7: 163, 8: 195, 9: 233, 10: 271}
OUR_2026 = {1: 13, 2: 28, 3: 51, 4: 82, 5: 117, 6: 145, 7: 176, 8: 212, 9: 256, 10: 294, 11: 325, 12: 370, 13: 400}
FIRST_MOMENT = {1: 14, 2: 31, 3: 57, 4: 101, 5: 150, 6: 213, 7: 288, 8: 376, 9: 477, 10: 590, 11: 716, 12: 855, 13: 1006}

BAND_COLORS = {
    5: "#10b981",
    6: "#06b6d4",
    7: "#3b82f6",
    8: "#8b5cf6",
    9: "#f59e0b",
    10: "#ef4444",
}

BG = "#0b1120"
PANEL = "#111827"
GRID = "#1e293b"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"


def fit_censored_exp_mle(band_dict):
    """Exact censored-exponential MLE: lambda(n) = exp(a + b*(n - n0)).
    Returns (n0, a, b) maximizing sum_i [ d_i * log(lambda_i) - T_i * lambda_i ].
    """
    ns = np.array(sorted(band_dict.keys()), dtype=float)
    ts = np.array([band_dict[int(n)][0] for n in ns], dtype=float)
    ds = np.array([band_dict[int(n)][1] for n in ns], dtype=float)
    n0 = float(np.mean(ns))
    x = ns - n0
    # Newton-Raphson on concave log-likelihood for rate lambda = exp(alpha - beta*x)
    # where E[T] = 1/lambda = exp(-alpha + beta*x)
    alpha = -math.log(max(float(np.mean(ts[ds > 0])), 1e-6))
    beta = 0.45
    for _ in range(40):
        lam = np.exp(np.clip(alpha - beta * x, -30, 30))
        g_a = np.sum(ds - ts * lam)
        g_b = np.sum(-ds * x + ts * lam * x)
        h_aa = -np.sum(ts * lam)
        h_ab = np.sum(ts * lam * x)
        h_bb = -np.sum(ts * lam * x * x)
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        alpha -= da
        beta -= db
        if abs(da) + abs(db) < 1e-11:
            break
    # Return in convention: log(E[T]) = a_mean + b_mean*(n - n0)
    return n0, -alpha, beta


def style_axes(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.85)


def fmt_t(v):
    if v >= 1000:
        return f"{v/1000:.1f}Q"
    if v >= 100:
        return f"{v:.0f}T"
    if v >= 10:
        return f"{v:.1f}T"
    return f"{v:.2f}T"


def tile_color(t_val, solved):
    if not solved:
        return ("#1e293b", "#475569", MUTED)
    if t_val < 5:
        return ("#064e3b", "#10b981", "#a7f3d0")
    if t_val < 50:
        return ("#14532d", "#22c55e", "#bbf7d0")
    if t_val < 400:
        return ("#78350f", "#f59e0b", "#fde68a")
    if t_val < 2000:
        return ("#7f1d1d", "#ef4444", "#fecaca")
    return ("#581c87", "#a855f7", "#e9d5ff")


def make_heatmap(fits):
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=180, facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    bands = [5, 6, 7, 8, 9, 10]
    row_ranges = {
        5: (106, 120),
        6: (135, 148),
        7: (164, 179),
        8: (196, 215),
        9: (234, 258),
        10: (272, 296),
    }

    max_cols = max(hi - lo + 1 for lo, hi in row_ranges.values())
    ax.set_xlim(-2.6, max_cols + 0.6)
    ax.set_ylim(-1.1, len(bands) + 1.35)

    ax.text(
        -2.4, len(bands) + 0.92,
        "Sidelobe Hunter — 99 Lengths Below the Published PSL, 106–300 (No Gaps)",
        color=TEXT, fontsize=15, fontweight="bold", va="center",
    )
    ax.text(
        -2.4, len(bands) + 0.42,
        "Solid tiles = verified sequences with measured trillion-evals (T) cost · Dashed tiles = unfinished runs with Censored-MLE median T prediction",
        color=MUTED, fontsize=9.5, va="center",
    )

    for r_idx, psl in enumerate(bands):
        y = len(bands) - 1 - r_idx
        lo, hi = row_ranges[psl]
        n0, a, b = fits[psl]
        solved_count = sum(1 for n, (_, st) in MEASURED_T[psl].items() if st == 1)

        ax.text(
            -2.4, y + 0.44, f"PSL = {psl}",
            color=BAND_COLORS[psl], fontsize=11, fontweight="bold", va="center",
        )
        ax.text(
            -2.4, y + 0.14, f"{solved_count} lengths ({lo}–{lo + solved_count - 1})",
            color=MUTED, fontsize=8.3, va="center",
        )

        for c_idx, n in enumerate(range(lo, hi + 1)):
            info = MEASURED_T[psl].get(n)
            solved = info is not None and info[1] == 1
            if solved:
                t_val = info[0]
                label = fmt_t(t_val)
            else:
                med_t = math.log(2.0) * math.exp(a + b * (n - n0))
                t_val = med_t
                label = f"~{fmt_t(med_t)}"

            fc, ec, tc = tile_color(t_val, solved)
            ls = "-" if solved else "--"
            lw = 1.3 if solved else 1.0
            rect = patches.FancyBboxPatch(
                (c_idx + 0.06, y + 0.07), 0.88, 0.74,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
            )
            ax.add_patch(rect)
            ax.text(
                c_idx + 0.50, y + 0.55, str(n),
                color=TEXT if solved else MUTED,
                fontsize=8.3, fontweight="bold" if solved else "normal",
                ha="center", va="center",
            )
            ax.text(
                c_idx + 0.50, y + 0.25, label,
                color=tc, fontsize=6.7, ha="center", va="center", family="monospace",
            )

    # Legend bar at bottom
    legend_items = [
        ("< 5T", "#064e3b", "#10b981", "-"),
        ("5–50T", "#14532d", "#22c55e", "-"),
        ("50–400T", "#78350f", "#f59e0b", "-"),
        ("400T–2Q", "#7f1d1d", "#ef4444", "-"),
        ("> 2Q", "#581c87", "#a855f7", "-"),
        ("Open Cliff (MLE Median)", "#1e293b", "#64748b", "--"),
    ]
    lx = -2.4
    for txt, fc, ec, ls in legend_items:
        rect = patches.FancyBboxPatch(
            (lx, -0.72), 0.45, 0.34,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle=ls,
        )
        ax.add_patch(rect)
        ax.text(lx + 0.62, -0.55, txt, color=MUTED, fontsize=8.8, va="center")
        lx += 2.65 if len(txt) < 10 else 5.0

    plt.tight_layout(pad=0.5)
    out = FIG_DIR / "frontier_heatmap.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def make_scaling_curves(fits):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=180, facecolor=BG)
    style_axes(ax1)
    style_axes(ax2)

    # Left panel: Log T-evals vs N across PSL 5..10 with Censored-MLE fits
    for psl in [5, 6, 7, 8, 9, 10]:
        col = BAND_COLORS[psl]
        n0, a, b = fits[psl]
        mult = math.exp(b)
        xs_s, ys_s = [], []
        for n, (t_val, st) in sorted(MEASURED_T[psl].items()):
            if st == 1:
                xs_s.append(n)
                ys_s.append(t_val)
        ax1.scatter(xs_s, ys_s, color=col, s=26, alpha=0.9, edgecolors="#0b1120", linewidths=0.5, zorder=4)
        x_grid = np.linspace(min(xs_s), max(xs_s) + 3, 80)
        y_med = math.log(2.0) * np.exp(a + b * (x_grid - n0))
        ax1.plot(
            x_grid, y_med, color=col, linewidth=2.0, alpha=0.92,
            label=f"PSL={psl}  (×{mult:.2f}/len, N≤{max(xs_s)})",
        )

    ax1.axhline(10000.0, color="#a855f7", linestyle="--", linewidth=1.2, alpha=0.8)
    ax1.text(107, 13000.0, "10Q Compute Cliff (~15h @ RTX PRO 6000)", color="#c084fc", fontsize=8.5)
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 50000)
    ax1.set_xlim(102, 302)
    ax1.set_xlabel("Binary Sequence Length N", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Measured / Median Trillion Evaluations (T)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_title("Censored-MLE Exponential Cost Scaling (PSL 5–10)", color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor="#334155", labelcolor=TEXT, fontsize=8.6)

    # Right panel: cost residuals by N mod 4 across the 99 solved lengths
    mod_res = {0: [], 1: [], 2: [], 3: []}
    for psl in [5, 6, 7, 8, 9, 10]:
        n0, a, b = fits[psl]
        for n, (t_val, st) in MEASURED_T[psl].items():
            if st == 1:
                pred_mean = math.exp(a + b * (n - n0))
                mod_res[n % 4].append(t_val / pred_mean)

    labels = ["N ≡ 0 (mod 4)", "N ≡ 1 (mod 4)", "N ≡ 2 (mod 4)", "N ≡ 3 (mod 4)"]
    bar_cols = ["#10b981", "#64748b", "#64748b", "#64748b"]
    geo_means = [float(np.exp(np.mean(np.log(mod_res[r])))) for r in range(4)]
    medians = [float(np.median(mod_res[r])) for r in range(4)]

    x_pos = np.arange(4)
    bars = ax2.bar(x_pos, geo_means, width=0.52, color=bar_cols, alpha=0.82, edgecolor=TEXT, linewidth=0.8, zorder=3)
    ax2.axhline(1.0, color=MUTED, linestyle="--", linewidth=1.1, zorder=2)

    # Overlay individual scatter residuals jittered
    rng = np.random.default_rng(42)
    for r in range(4):
        vals = np.array(mod_res[r])
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax2.scatter(np.full_like(vals, r) + jit, vals, color=TEXT, alpha=0.35, s=16, zorder=4)
        ax2.text(
            r, geo_means[r] * 1.18,
            f"GM={geo_means[r]:.2f}×\n(n={len(vals)})",
            color=TEXT, fontsize=8.8, ha="center", va="bottom", fontweight="bold",
        )

    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 18.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, color=TEXT, fontsize=9.2)
    ax2.set_ylabel("Actual T / Smooth-Fit Expected T (log scale)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax2.set_title("Cost by N mod 4  (C(k) + C(N−k) ≡ N mod 4)", color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax2.text(
        0.03, 0.04,
        "Lengths with N ≡ 0 (mod 4) ran cheaper than the fitted trend;\n1, 2 and 3 (mod 4) sat close together. A hint, not a law.",
        transform=ax2.transAxes, color=MUTED, fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor="#334155"),
    )

    plt.tight_layout(pad=1.5)
    out = FIG_DIR / "scaling_curves.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def make_ceilings_and_long(fits):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180, facecolor=BG)
    style_axes(ax1)
    style_axes(ax2)

    # Left panel: existence estimates vs longest published / verified length (PSL 1..10)
    ps = np.arange(1, 11)
    quad = 4 * ps * ps + 3 * ps + 6
    fm = np.array([FIRST_MOMENT[int(p)] for p in ps])
    lit = np.array([LIT_2021[int(p)] for p in ps])
    ours = np.array([OUR_2026[int(p)] for p in ps])

    ax1.plot(ps, fm, "--", color="#64748b", linewidth=1.8, label="1st-Moment Existence Wall (indep. lags)")
    ax1.plot(ps, quad, ":", color="#f59e0b", linewidth=2.1, label="Fit through proven maxima: 4P² + 3P + 6")
    ax1.fill_between(ps, lit, ours, where=(ps >= 5), color="#10b981", alpha=0.20, label="Our extension (99 lengths)")
    ax1.plot(ps, lit, "o-", color="#94a3b8", linewidth=1.8, markersize=5, label="Published (proven 1–4; 2008 / 2021 tables 5–10)")
    ax1.plot(ps, ours, "o-", color="#10b981", linewidth=2.6, markersize=6.5, label="Longest verified here")

    # Highlight proven optima (P=1..4)
    ax1.scatter([1, 2, 3, 4], [13, 28, 51, 82], color="#38bdf8", s=65, zorder=6, label="Exhaustively Proven Maxima (P=1..4)")

    # Annotate key breakthroughs
    ax1.annotate("PSL=5: 105 → 117\n(+12 past 2008 wall)", xy=(5, 117), xytext=(1.5, 365),
                 arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.2), color="#a7f3d0", fontsize=8.3, fontweight="bold")
    ax1.annotate("N=256 @ PSL=9\n(+23 solid 234–256)", xy=(9, 256), xytext=(8.8, 95),
                 arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.2), color="#a7f3d0", fontsize=8.3, fontweight="bold")

    ax1.set_xlim(0.7, 10.4)
    ax1.set_ylim(0, 1.12 * max(float(np.max(fm)), float(np.max(quad)), float(np.max(ours))))
    ax1.set_xlabel("Peak Sidelobe Level (PSL)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Maximum Verified Sequence Length N", color=TEXT, fontsize=10.5, fontweight="bold")
    ax1.set_title("Existence Estimates vs. Longest Known Length (PSL 1–10)", color=TEXT, fontsize=11.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor="#334155", labelcolor=TEXT, fontsize=8.2)

    # Right panel: PSL / sqrt(N) across FOUR orders of magnitude (N=106..1,048,577)!
    mpsl_n, mpsl_r = [], []
    with open(ROOT / "records" / "mpsl_105_records.csv", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            n = int(row["n"])
            p = int(row["psl"])
            mpsl_n.append(n)
            mpsl_r.append(p / math.sqrt(n))

    long_n, long_r = [], []
    with open(ROOT / "records" / "long_psl_records.csv", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            n = int(row["n"])
            p = int(row["psl"])
            long_n.append(n)
            long_r.append(p / math.sqrt(n))

    # Best published values at 2^k - 1 and 10^6 (Brest et al. 2026, Table 4; J-Brest/LABS archive, May 2026)
    pub_long_n = [1023, 2047, 4095, 8191, 16383, 32767, 65535, 131071, 262143, 524287, 1000000, 1048575]
    pub_long_p = [22,   32,   45,   65,   93,    133,   189,   269,    380,    540,    763,     766]
    pub_long_r = [p / math.sqrt(n) for n, p in zip(pub_long_n, pub_long_p)]

    ax2.scatter(mpsl_n, mpsl_r, color="#10b981", s=24, alpha=0.85, label="Group 1: N = 106..300 (plus 6 past 300)")
    ax2.plot(pub_long_n, pub_long_r, "s--", color="#94a3b8", linewidth=1.4, markersize=4.5, alpha=0.85, label="Published (Brest et al. 2026; J-Brest/LABS)")
    ax2.plot(long_n, long_r, "o-", color="#38bdf8", linewidth=2.2, markersize=5.2, label="Group 2: 2^k − 1, 2^k, 2^k + 1 (plus 10^6)")

    ax2.axhline(0.5, color="#10b981", linestyle=":", linewidth=1.1, alpha=0.6)
    ax2.text(120, 0.468, "0.50 √N (PSL=5..9 GPU frontier)", color="#6ee7b7", fontsize=8.0)
    ax2.axhline(0.75, color="#38bdf8", linestyle=":", linewidth=1.1, alpha=0.6)
    ax2.text(1500, 0.760, "0.75 √N (million-bit Legendre beam regime)", color="#7dd3fc", fontsize=8.0)

    ax2.annotate("N=1,000,000\nPSL=739 (0.739√N)\n24 below J-Brest/LABS",
                 xy=(1000000, 739 / 1000.0), xytext=(45000, 0.655),
                 arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.2), color="#bae6fd", fontsize=8.3, fontweight="bold")
    ax2.annotate("N=117, PSL=5\n(0.462√N)",
                 xy=(117, 5 / math.sqrt(117)), xytext=(220, 0.43),
                 arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.2), color="#a7f3d0", fontsize=8.2, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(80, 2000000)
    ax2.set_ylim(0.41, 0.81)
    ax2.set_xlabel("Sequence Length N (log scale, 10² to 10⁶)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Normalized Tightness  PSL / √N  (lower is tighter)", color=TEXT, fontsize=10.5, fontweight="bold")
    ax2.set_title("Unified Sidelobe Tightness Across 4 Orders of Magnitude", color=TEXT, fontsize=11.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor="#334155", labelcolor=TEXT, fontsize=8.1)

    plt.tight_layout(pad=1.5)
    out = FIG_DIR / "theoretical_ceilings.png"
    fig.savefig(out, dpi=180, facecolor=BG)
    plt.close(fig)
    return out


def main():
    fits = {p: fit_censored_exp_mle(MEASURED_T[p]) for p in [5, 6, 7, 8, 9, 10]}
    print("Censored-MLE fits (log E[T] = a + b*(N - n0)):")
    for p, (n0, a, b) in fits.items():
        print(f"  PSL={p:2d}: n0={n0:5.1f} a={a:+.4f} b={b:.4f} (x{math.exp(b):.3f}/len)")
    f1 = make_heatmap(fits)
    f2 = make_scaling_curves(fits)
    f3 = make_ceilings_and_long(fits)
    print(f"Generated:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
