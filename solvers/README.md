# Solvers

Sidelobe Hunter ships two complementary high-performance solver architectures covering both the exact low-PSL frontier (`N = 106..400`) and million-bit constructive upper bounds (`N = 1,023..1,048,577`).

---

## 1. Portable Standalone CUDA V19.7 (`solvers/cuda/v19_hunter.cu`)

Compiles with standard `nvcc` on any NVIDIA GPU from **Turing (`sm_75`, T4)** through **Ada (`sm_89`, L4)**, **Hopper (`sm_90`, H100)**, and **Blackwell (`sm_120`, RTX 5070 Ti / RTX PRO 6000)**:

```bash
# Example: compile for NVIDIA L4 (sm_89) targeting N=256, PSL <= 9
nvcc -O3 -arch=sm_89 -DN_BITS=256 solvers/cuda/v19_hunter.cu -o v19_n256
./v19_n256 --target 9 --seconds 3600 --steps 6400 --bpsm 6 --stop-on-record
```

Key algorithmic techniques:
- **1 warp (32 threads) = 1 independent walker** holding the full aperiodic autocorrelation vector $C_1 \dots C_{N-1}$ in warp registers.
- **$O(N)$ algebraic polynomial-delta $L_2$ surface** ($C$, $D_+$, $G_+$) with fused updates and native warp reductions (`__reduce_*_sync` on `sm_80+` with butterfly shuffle fallback on `sm_75`).
- **4-end-shift teleport moves** with $O(1)$ shift energy + exact witness side-catch.
- **Exact $O(1)$ 2-flip lookahead** across all 28 unordered pairs of the top-8 single-flip candidates in parallel across warp lanes.
- **Interleaved 2-bank rolling Bloom filter** in shared memory to prevent short cycles.

---

## 2. Production Blackwell V19.10 Engine (`solvers/blackwell/blackwell_v19_hunter.rs`)

Single-file Rust + inline CUDA NVRTC JIT solver tuned for NVIDIA Blackwell (`sm_120`, `~75B evals/s` on RTX 5070 Ti):

```powershell
rustc -O -C target-cpu=native solvers/blackwell/blackwell_v19_hunter.rs -o blackwell_v19_hunter.exe
.\blackwell_v19_hunter.exe --n 256 --target 9 --seconds 3600 --steps 6400 --bpsm 6 --wpb 4 --mode look75 --reuse-downhill --fused-flip --hash-mode shared --fifo-words 256 --dbl-v 36 --dbl-lo 444 --dbl-hi 648 --mask-single 2 --pressure-w 24 --pressure-gate 38 --fast-slots --stop-on-record
```

Adds bit-parallel funnel-shift single- and two-flip side-catch scanning, gated violation-pressure tie-breaking (`1.9×` higher deep-tail near-miss yield per trillion evals), and a 1-load shared FIFO tag table.

---

## 3. Long-Length AVX-512 Beam + Spectral Solver (`solvers/long_psl/`)

Targets constructive binary low-PSL sequences from **`N = 1,023` up to `N = 1,048,577`** by screening rotated prime-period Legendre windows and running a deterministic coupled-probability AVX-512 beam search (with exact two-flip finishes and GPU-accelerated RTX screening in `long_psl_rtx.py`):

```powershell
# Compile on an x86-64 CPU with AVX-512 BW/VBMI/VNNI (e.g. AMD Zen 5)
rustc --edition 2021 -C opt-level=3 -C target-cpu=native `
  --cfg sparse_cost --cfg top_pairs --cfg chance --cfg chance_rows `
  --cfg long_ball --cfg pair_catch --cfg urgent --cfg cover --cfg beam `
  --cfg joint --cfg byte_rows --cfg shortlist --cfg fringe --cfg row_filter `
  --cfg teacher --cfg aggregate `
  solvers/long_psl/cpu_long_psl.rs -o long_psl_solver.exe
```

To verify the archived long-length witnesses (`N = 1,023 .. 1,048,577`, plus one alternate at `2^20`) without compiling Rust:

```bash
python scripts/verify_long_psl.py records/long_psl records/long_psl/alternates
```
