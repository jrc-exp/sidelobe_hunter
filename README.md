# Sidelobe Hunter

**GPU and CPU searches for binary sequences with a low peak sidelobe level (PSL), with verified sequences in two groups:**

1. **Lengths 106–300:** 99 lengths where our sequence's PSL is one below the best published value we found, in six unbroken runs.
2. **Lengths near powers of two, 2^10 − 1 through 2^20 + 1:** 33 constructive upper bounds. All 11 powers of two beat the published values. At 2^k − 1, we improve 8 of 11 lengths and tie the other 3.

Every sequence here can be checked in exact integer arithmetic with the Python standard library. The 105 short sequences take under a second. The long witnesses also rebuild bit for bit from a stated prime, phase and list of sign flips.

"Best published" means the lowest value we could find in the literature and public archives as of December 18, 2026. None of this has been peer reviewed, and none of these values is proved optimal.

---

## Problem

Given a binary sequence $s = (s_0, \dots, s_{N-1}) \in \{-1, +1\}^N$, its aperiodic autocorrelation at lag $k \in \{1, \dots, N-1\}$ is

$$C_k(s) = \sum_{j=0}^{N-1-k} s_j s_{j+k}.$$

- **Peak sidelobe level:** $\mathrm{PSL}(s) = \max_{1 \le k \le N-1} |C_k(s)|$, or $20 \log_{10}(\mathrm{PSL}/N)$ in dB.
- **Sidelobe energy and merit factor:** $E(s) = \sum_{k=1}^{N-1} C_k(s)^2$ and $F(s) = N^2 / (2E(s))$.

Low-PSL binary sequences are used as phase codes (BPSK) for pulse compression in radar and sonar, and for synchronization.

---

## Group 1 — lengths 106 to 300 (99 lengths)

The published frontier for these lengths comes from Nunn and Coxson (2008) up to 105, and from the 2021 tables of Dimitrov, Baitcheva and Nikolov and of Brest and Bošković for 106–300. Brest et al. (2026) still cite those tables as current.

| PSL | Published PSL at these lengths | Our lengths | Count | Best merit factor $F$ |
| :---: | :---: | :---: | :---: | :---: |
| **5** | 6 (106–134) | `106..117` | **12** | `7.3078` |
| **6** | 7 (135–163) | `135..145` | **11** | `6.2117` |
| **7** | 8 (164–195) | `164..176` | **13** | `6.1043` |
| **8** | 9 (196–233) | `196..212` | **17** | `6.4096` |
| **9** | 10 (234–271) | `234..256` | **23** | `5.5636` |
| **10** | 11 (272–300) | `272..294` | **23** | `5.4461` |
| **Total** | | | **99** | |

Each run starts at the first length where the published PSL steps up, and has no gaps. The PSL 9 run includes **N = 256** (−29.08 dB, against −28.16 dB at the published PSL 10).

The OEIS entry [A281476](https://oeis.org/A281476) ("maximum length of binary sequences with corresponding peak sidelobe level") lists 13, 28, 51, 82, 105. Our PSL 5 sequences at lengths 106–117 show that the fifth term, which comes from Nunn and Coxson's best-known table, is too small: **a(5) ≥ 117**.

The full table with every sequence is in [`records/RECORDS.md`](records/RECORDS.md) and [`records/mpsl_105_records.csv`](records/mpsl_105_records.csv).

![Frontier heatmap across PSL 5-10](docs/figures/frontier_heatmap.png)

---

## Group 2 — powers of two and their neighbors (33 lengths)

For each $k = 10..20$ we built sequences at $2^k - 1$, $2^k$ and $2^k + 1$. Each starts from a rotated Legendre sequence for a prime near $N$. FFT screening picks promising phases, then a deterministic beam search with a shrinking horizon flips about 1% of the signs.

The published values are from Brest et al. (2026), Tables 2 and 4, and from the [J-Brest/LABS](https://github.com/J-Brest/LABS) archive (May 2026). At a power of two, the second number is the bound you get by appending one sign to the published $2^k - 1$ sequence, since that moves each sidelobe by at most one.

| | $2^k - 1$ | Ours vs published | $2^k$ | Ours vs published · extension bound | $2^k + 1$ | Ours |
| --- | ---: | :---: | ---: | :---: | ---: | :---: |
| 2^10 | 1,023 | **22** vs 22 (tie) | 1,024 | **22** vs 24 · 23 | 1,025 | **22** |
| 2^11 | 2,047 | **31** vs 32 | 2,048 | **31** vs 34 · 33 | 2,049 | **31** |
| 2^12 | 4,095 | **45** vs 45 (tie) | 4,096 | **45** vs 49 · 46 | 4,097 | **45** |
| 2^13 | 8,191 | **65** vs 65 (tie) | 8,192 | **64** vs 69 · 66 | 8,193 | **65** |
| 2^14 | 16,383 | **92** vs 93 | 16,384 | **92** vs 101 · 94 | 16,385 | **92** |
| 2^15 | 32,767 | **131** vs 133 | 32,768 | **131** vs 146 · 134 | 32,769 | **131** |
| 2^16 | 65,535 | **187** vs 189 | 65,536 | **187** vs 209 · 190 | 65,537 | **187** |
| 2^17 | 131,071 | **266** vs 269 | 131,072 | **266** vs 300 · 270 | 131,073 | **266** |
| 2^18 | 262,143 | **377** vs 380 | 262,144 | **377** vs 438 · 381 | 262,145 | **377** |
| 2^19 | 524,287 | **536** vs 540 | 524,288 | **536** vs 631 · 541 | 524,289 | **536** |
| 2^20 | 1,048,575 | **759** vs 766 | 1,048,576 | **759** vs 1000 · 767 | 1,048,577 | **759** |

We found no published values at $2^k + 1$. Compared with appending one sign to our own $2^k$ sequence, we match that bound at 8,193 and are one lower at the other ten lengths.

At $2^{19}$ and $2^{20}$, one word covers three lengths. Drop its last bit, or append a plus sign, and the PSL stays at 536 or 759. The $2^{20}$ file in `records/long_psl/` is that three-length word, with 3 lags at the peak. A second 759 with only 2 peak lags and lower energy is in [`records/long_psl/alternates/`](records/long_psl/alternates/). It rises to 760 when trimmed or extended.

Every witness is indexed in [`records/long_psl_records.csv`](records/long_psl_records.csv), which also lists the published value and extension bound for each length.

---

## Other results

- **Lengths 320–400.** We tried a few round lengths past the published tables: PSL 11 at 320 and 325, 12 at 360, 365 and 370, and 13 at 400. Each took between 3 and 128 seconds on one rented GPU. We found no complete published table past 300. The nearest values we know of are 12 at 324 and 13 at 361 (Brest and Bošković, 2021). These sequences are in the CSV, with the published column left blank.
- **N = 1,000,000.** PSL 739, against 763 in the J-Brest/LABS archive.

---

## How fast the searches got harder

These come from the hand-recorded cost table in `scripts/generate_figures.py`, which mixes runs from several versions of the search.

1. **Cost per extra length:** a censored exponential fit over the solved and unfinished runs gives a growth of about ×1.46 to ×1.94 for each additional bit, depending on the PSL.
2. **Multiples of four:** for any binary sequence, $C_k + C_{N-k} \equiv N \pmod 4$, because the two counts of disagreements at complementary lags must share parity. In our runs, lengths with $N \equiv 0 \pmod 4$ cost about half as much as the others: a geometric mean of 0.39 times the fitted trend, against 0.75 to 0.80 for lengths that are 1, 2 or 3 mod 4. With 99 lengths and a test chosen after looking, treat that as a hint rather than a law.

![Censored-MLE scaling curves and the mod-4 effect](docs/figures/scaling_curves.png)

![Existence estimates and PSL / sqrt(N) across both groups](docs/figures/theoretical_ceilings.png)

> **Interactive explorer:** open [`docs/index.html`](docs/index.html) locally, or enable GitHub Pages on `/docs`. It loads Tailwind from its CDN, so it needs a network connection.

---

## Verification (standard library only)

Requires Python 3.10+:

```bash
# All 105 short sequences in exact integer arithmetic (under a second)
python scripts/verify_records.py

# Any single sequence
python scripts/verify_sequence.py --n 256 --hex <HEX>

# Long witnesses: exact product, independent XOR count and the Legendre recipe
# (the million-bit files take several minutes each in pure Python)
python scripts/verify_long_psl.py records/long_psl/n8192_psl64_e6562424.json
python scripts/verify_long_psl.py records/long_psl records/long_psl/alternates

# Regenerate the figures (needs matplotlib and numpy)
python scripts/generate_figures.py
```

---

## Repository layout

```text
sidelobe_hunter/
├── records/
│   ├── mpsl_105_records.csv       # 99 lengths in 106..300, plus 6 lengths past 300
│   ├── long_psl_records.csv       # 34 long witnesses with published comparisons
│   ├── RECORDS.md                 # Both groups as Markdown tables
│   └── long_psl/                  # JSON witnesses with Legendre recipes (alternates/ holds a second 2^20 word)
├── solvers/
│   ├── README.md                  # Build notes for the three solvers
│   ├── cuda/v19_hunter.cu         # Portable CUDA solver (sm_75 to sm_120)
│   ├── blackwell/blackwell_v19_hunter.rs  # Rust + NVRTC version 19 solver for the short lengths
│   └── long_psl/                  # AVX-512 beam solver and GPU phase screening
├── scripts/
│   ├── verify_records.py          # Exact verifier for the short sequences
│   ├── verify_sequence.py         # Single-sequence verifier
│   ├── verify_long_psl.py         # Exact verifier and recipe check for long witnesses
│   └── generate_figures.py        # Figures in docs/figures/
├── docs/
│   ├── index.html                 # Interactive explorer
│   └── figures/                   # PNG figures
└── LICENSE                        # MIT
```

See [`solvers/README.md`](solvers/README.md) for `nvcc` and `rustc` build commands.

---

## Credits and references

### Authorship
- **Campaign lead and compute:** Joseph (`@jrc-exp`), on a local NVIDIA RTX 5070 Ti and AMD Ryzen 7 9800X3D, plus rented Google Colab GPUs (NVIDIA RTX PRO 6000 Blackwell and L4).
- **AI-assisted solver design and analysis:** written with AI coding agents (Gemini and Claude), including the CUDA kernels, incremental update rules, beam search and verification.

### Prior work
1. **C. J. Nunn and G. E. Coxson (2008).** "Best-Known Autocorrelation Peak Sidelobe Levels for Binary Codes of Length 71 to 105," *IEEE Transactions on Aerospace and Electronic Systems* 44(1), 392–395. [doi:10.1109/TAES.2008.4517015](https://doi.org/10.1109/TAES.2008.4517015)
2. **A. N. Leukhin and E. N. Potekhin (2014).** "Exhaustive Search for Optimal Minimum Peak Sidelobe Binary Sequences up to Length 80." [doi:10.1007/978-3-319-12325-7_14](https://doi.org/10.1007/978-3-319-12325-7_14)
3. **M. Dimitrov, T. Baitcheva and N. Nikolov (2021).** "Hybrid Constructions of Binary Sequences with Low Autocorrelation Sidelobes." [arXiv:2104.10477](https://arxiv.org/abs/2104.10477)
4. **J. Brest and B. Bošković (2021).** "Low Autocorrelation Binary Sequences: Best-Known Peak Sidelobe Level Values," *IEEE Access* 9, 67713–67723. [doi:10.1109/ACCESS.2021.3077541](https://doi.org/10.1109/ACCESS.2021.3077541)
5. **B. Bošković and J. Brest (2024).** "Two-phase Optimization of Binary Sequences with Low Peak Sidelobe Level Value," *Expert Systems with Applications* 251. [arXiv:2107.09801](https://arxiv.org/abs/2107.09801)
6. **J. Brest et al. (2026).** "Binary Sequences with Low Aperiodic Autocorrelations: Small Peak Sidelobe Levels," *IEEE Access*. [doi:10.1109/ACCESS.2026.3753847](https://doi.org/10.1109/ACCESS.2026.3753847), preprint [202605.0907](https://www.preprints.org/manuscript/202605.0907). Sequence archive at [J-Brest/LABS](https://github.com/J-Brest/LABS).
7. **B. Bošković, F. Brglez and J. Brest (2017).** "Low-Autocorrelation Binary Sequences: On Improved Merit Factors and Runtime Predictions to Achieve Them," *Applied Soft Computing* 56, 262–285. Source of the self-avoiding walk search. [arXiv:1406.5301](https://arxiv.org/abs/1406.5301)
8. **T. Packebusch and S. Mertens (2016).** "Low Autocorrelation Binary Sequences," eq. 15, for the parity relation between complementary lags. [arXiv:1512.02475](https://arxiv.org/abs/1512.02475)
9. **OEIS [A281476](https://oeis.org/A281476).** Maximum length of binary sequences with a given peak sidelobe level.

---

## License

MIT. See [`LICENSE`](LICENSE). The sequences in [`records/`](records/) are free to reuse with attribution.
