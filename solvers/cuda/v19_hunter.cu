// ============================================================================
// STANDALONE CUDA C++ V19: 28-LANE PARALLEL O(1) 2-FLIP LOOKAHEAD
//   + INTERLEAVED 3-LOAD ROLLING BLOOM + ALGEBRAIC O(N) L2 + 4 END-SHIFTS
// ============================================================================
// Port of solvers/blackwell/blackwell_v19_hunter.rs (--mode look75) for Linux
// GPUs (RTX PRO 6000 Blackwell sm_120, H100 sm_90, L4 sm_89, A100 sm_80).
//
// Compile:
//   nvcc -O3 -arch=sm_120 -DN_BITS=256 solvers/cuda/v19_hunter.cu -o v19_n256
// Run:
//   ./v19_n256 --target 9 --seconds 18000 --steps 6400 --bpsm 6 --wpb 4 --stop-on-record --out /content/colab_results
// ============================================================================

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <unordered_set>
#include <chrono>

#ifndef N_BITS
#define N_BITS 256
#endif

#ifndef WARPS_PER_BLOCK
#define WARPS_PER_BLOCK 4
#endif

#define M_LEN (N_BITS + 2)
#define LAGS_PER_LANE ((N_BITS + 31) / 32)
#define M_PER_LANE ((M_LEN + 31) / 32)
#define D2_PER_LANE ((2 * M_LEN + 31) / 32)
#define BLOOM_WORDS 256
#define ROLL_MASK 4095u
#define ROLL_EPOCH 384

__device__ __forceinline__ unsigned long long splitmix64_dev(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long zobrist_bit(int i) {
    return splitmix64_dev((unsigned long long)(i + 1) * 0xD1B54A32D192ED03ULL);
}

// V19.6: 1-Load 3x10-bit FIFO Tag Table (256 words, zero epoch clear)
__device__ __forceinline__ unsigned int saw_tag(unsigned long long h) {
    unsigned int t = (unsigned int)(h >> 54);
    return t == 0 ? 1u : t;
}

__device__ __forceinline__ int bloom_contains(const unsigned int* tab, unsigned long long h) {
    const unsigned int ones = 1u | (1u << 10) | (1u << 20);
    unsigned int v = tab[(unsigned int)h & (BLOOM_WORDS - 1u)] ^ (saw_tag(h) * ones);
    return ((v - ones) & ~v & (ones << 9)) != 0;
}

__device__ __forceinline__ void bloom_insert(unsigned int* tab, unsigned long long h) {
    unsigned int slot = (unsigned int)h & (BLOOM_WORDS - 1u);
    tab[slot] = (tab[slot] << 10) | saw_tag(h);
}

__device__ __forceinline__ unsigned long long xorshift64(unsigned long long &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

__device__ __forceinline__ int warp_reduce_max(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
#endif
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ unsigned int warp_reduce_min_u32(unsigned int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned int o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o < v) v = o;
    }
    return v;
#endif
}

__device__ __forceinline__ unsigned long long warp_reduce_xor_u64(unsigned long long v) {
#if __CUDA_ARCH__ >= 800
    unsigned int lo = __reduce_xor_sync(0xFFFFFFFFu, (unsigned int)v);
    unsigned int hi = __reduce_xor_sync(0xFFFFFFFFu, (unsigned int)(v >> 32));
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v ^= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

// V19.5: Shared-Memory Zobrist Table hash shifts
__device__ __forceinline__ unsigned long long hash_left_shift(const signed char* X, const unsigned long long* ztab, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane; j < N_BITS - 1; j += 32) {
        if (X[j + 2] > 0) h ^= ztab[j];
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= ztab[N_BITS - 1];
    return h;
}

__device__ __forceinline__ unsigned long long hash_right_shift(const signed char* X, const unsigned long long* ztab, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane + 1; j < N_BITS; j += 32) {
        if (X[j] > 0) h ^= ztab[j];
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= ztab[0];
    return h;
}

// V19.4: Fused C-Into-Flip (1 barrier instead of 2)
__device__ __forceinline__ void apply_edit(
    int lane, signed char* X, short* C, short* Dp, short* Gp, int p, int a
) {
    int next_c[M_PER_LANE];
    const int direction = (2 * p <= N_BITS + 1) ? 1 : -1;
    #pragma unroll
    for (int m = 0; m < M_PER_LANE; ++m) {
        int i = lane + (m << 5);
        if (i < N_BITS + 2) {
            int d = i - p;
            int r = p - d;
            int c = (int)C[d < 0 ? -d : d];
            int x = (int)X[i];
            int y = (unsigned int)r < (unsigned int)(N_BITS + 2) ? (int)X[r] : 0;
            int dp = (int)Dp[i + p] + 2 * a * x + (i == p ? 4 : 0);
            Dp[i + p] = (short)dp;
            Gp[i] = (short)((int)Gp[i] + a * (2 * c + dp) + 4 * y);
            next_c[m] = c + a * (x + y);
        }
    }
    __syncwarp();
    #pragma unroll
    for (int m = 0; m < M_PER_LANE; ++m) {
        int i = lane + (m << 5);
        int k = direction * (i - p);
        if (k > 0 && i <= N_BITS && i >= 1) C[k] = (short)next_c[m];
    }
    if (lane == 0) X[p] = (signed char)(a / 2);
    __syncwarp();
}

// V19.7: Zero-Spill 32-Lane Two-Flip Side Catch
__device__ __forceinline__ int saw_sides(const signed char* x, int p, int k) {
    int a = p > k ? (int)x[p - k] : 0;
    int b = p + k <= N_BITS ? (int)x[p + k] : 0;
    return a + b;
}

__device__ __forceinline__ int saw_cost(
    const signed char* x, const short* d, const short* g, int p
) {
    return 4 * (2 * N_BITS - 2 + (int)d[2 * p] - (int)x[p] * (int)g[p]);
}

__device__ __forceinline__ void saw_double_catch(
    int lane, const signed char* x, const short* c, const short* d, const short* g,
    int target, int lo, int hi, signed char* best, int& best_psl, int& best_v,
    long long& best_energy
) {
    const unsigned int full = 0xffffffffu;
    unsigned int live = 0;
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        int p = 1 + lane + 32 * b;
        if (p <= N_BITS && saw_cost(x, d, g, p) <= hi) live |= 1u << b;
    }
    int saved = 0, count = 0;
    #pragma unroll 1
    for (int b = LAGS_PER_LANE - 1; b >= 0; --b) {
        int lag = lane + 32 * b;
        int z = (lag > 0 && lag < N_BITS) ? (int)c[lag] : 0;
        unsigned int mask = __ballot_sync(full, z > target || z < -target);
        while (mask) {
            int k = 31 - __clz(mask);
            mask ^= 1u << k;
            k += 32 * b;
            int v = (int)c[k];
            int m = ((v < 0 ? -v : v) - target + 1) >> 1;
            int u = 2 * k < N_BITS ? 2 : 1;
            if (m > 2 * u) return;
            int sign = v < 0 ? -1 : 1;
            if (lane == count) saved = k | (m << 10) | ((v < 0) << 14);
            ++count;
            unsigned int todo = live;
            while (todo) {
                int strip = __ffs(todo) - 1;
                todo &= todo - 1;
                int p = 1 + lane + 32 * strip;
                int f = sign * (int)x[p] * saw_sides(x, p, k);
                if (f < m - u) live ^= 1u << strip;
            }
            if (__popc(__ballot_sync(full, live != 0)) < 2) return;
        }
    }
    int p = 0, delta = 0x3fffffff;
    while (live) {
        int j = 1 + lane + 32 * (__ffs(live) - 1);
        live &= live - 1;
        int cost = saw_cost(x, d, g, j);
        if (cost < delta) { p = j; delta = cost; }
    }
    unsigned int all = __ballot_sync(full, p != 0);
    unsigned int small = __ballot_sync(full, delta <= lo);
    unsigned int peers = p ? ((full << lane) << 1) & (delta <= lo ? all : small) : 0;
    if (!__any_sync(full, peers != 0)) return;
    for (int a = 0; a < count && a < 32; ++a) {
        int spec = __shfl_sync(full, saved, a);
        int k = spec & 1023;
        int m = (spec >> 10) & 15;
        int f = (spec & 16384 ? -1 : 1) * (int)x[p] * saw_sides(x, p, k);
        int need = m - f;
        unsigned int ge2 = __ballot_sync(full, f >= 2);
        unsigned int ge1 = __ballot_sync(full, f >= 1);
        unsigned int ge0 = __ballot_sync(full, f >= 0);
        unsigned int gem = __ballot_sync(full, f >= -1);
        unsigned int ok = need > 2 ? 0u : need == 2 ? ge2 : need == 1 ? ge1 : need == 0 ? ge0 : gem;
        ok |= 1u << ((lane + k) & 31);
        ok |= 1u << ((lane - k) & 31);
        peers &= ok;
        if (!__any_sync(full, peers != 0)) return;
    }
    for (;;) {
        unsigned int pending = __ballot_sync(full, peers != 0);
        if (!pending) return;
        int owner = __ffs(pending) - 1;
        int other = __shfl_sync(full, __ffs(peers) - 1, owner);
        if (lane == owner) peers &= peers - 1;
        int i = __shfl_sync(full, p, owner);
        int j = __shfl_sync(full, p, other);
        int a = (int)x[i], b = (int)x[j];
        int dist = i > j ? i - j : j - i;
        int peak = 0, energy = 0, bad = 0;
        #pragma unroll 1
        for (int block = 0; 32 * block + 1 < N_BITS; ++block) {
            int k = lane + 1 + 32 * block;
            int v = 0;
            if (k < N_BITS) {
                v = (int)c[k] - 2 * (a * saw_sides(x, i, k) + b * saw_sides(x, j, k))
                    + (k == dist ? 4 * a * b : 0);
            }
            int av = v < 0 ? -v : v;
            bad = __any_sync(full, av > target);
            if (bad) break;
            energy += v * v;
            peak = peak > av ? peak : av;
        }
        if (!bad) {
            best_psl = warp_reduce_max(peak);
            best_energy = (long long)warp_reduce_sum_i32(energy);
            best_v = 0;
            for (int t = lane + 1; t <= N_BITS; t += 32) {
                best[t - 1] = (signed char)((t == i || t == j) ? -x[t] : x[t]);
            }
            __syncwarp();
            return;
        }
    }
}

// Single-pass fused slide (V19.2): 1 read pass + 1 writeback pass, 7 fewer barriers
__device__ __forceinline__ void apply_slide(
    int lane, signed char* X, short* C, short* Dp, short* Gp, int dir, int z
) {
    const int n = N_BITS;
    const int s = (dir == 0) ? 1 : -1;
    const int q = (dir == 0) ? 1 : n;
    const int b = q + s * n;
    const int a = (int)X[q];
    unsigned int dd[M_PER_LANE], gcx[M_PER_LANE];
    int ghost = 0;

    #pragma unroll
    for (int m = 0; m < M_PER_LANE; ++m) {
        int d = lane + (m << 5);
        if (d <= n) {
            int t = q + s * d;
            int x = (int)X[t], r = (int)X[b - s * d];
            int lo = (int)Dp[t + q] - 2 * a * x + (d == 0);
            int hi = (int)Dp[t + b] + 2 * z * x + (d == n) - 2 * a * z * (d == 0);
            int g = (int)Gp[t] - a * (2 * (int)C[d] + lo) + z * (2 * (int)C[n - d] + hi) - 2 * a * z * r + a * (d == 0);
            int y = (d == 0) ? 0 : ((d == n) ? z : x);
            int c = (int)C[d];
            if (d > 0 && d < n) {
                c += z * r - a * x;
                ghost += c * ((d == 1) ? z : (int)X[b - s * (d - 1)]);
            }
            dd[m] = ((unsigned int)lo & 65535u) | ((unsigned int)hi << 16);
            gcx[m] = ((unsigned int)g & 65535u) | ((unsigned int)(4 * c + y + 1) << 16);
        }
    }
    int new_ghost = warp_reduce_sum_i32(ghost);
    __syncwarp();
    #pragma unroll
    for (int m = 0; m < M_PER_LANE; ++m) {
        int d = lane + (m << 5);
        if (d <= n) {
            int i = q + s * (d - 1);
            int cx = (short)(gcx[m] >> 16);
            Gp[i] = (short)gcx[m];
            X[i] = (signed char)((cx & 3) - 1);
            C[d] = (short)(cx >> 2);
            Dp[i + q - s] = (short)dd[m];
            if (d != 0) Dp[i + b - s] = (short)(dd[m] >> 16);
        }
    }
    if (lane == 0) {
        Gp[b] = (short)new_ghost;
        X[b] = 0;
        Dp[2 * b] = 0;
        Dp[2 * b - s] = 0;
    }
    __syncwarp();
}

struct V19Result {
    int best_psl;
    int best_vmass;
    int shifts_taken;
    int look_overrides;
    long long best_energy;
    unsigned long long evals;
};

__global__ void blackwell_v19_kernel(
    signed char* __restrict__ cur_seqs,
    signed char* __restrict__ best_seqs,
    V19Result* __restrict__ out_res,
    int n_walkers,
    int target_psl,
    int steps_per_round,
    unsigned long long round_seed,
    int dbl_v,
    int dbl_lo,
    int dbl_hi
) {
    __shared__ unsigned long long ztab[N_BITS];
    for (int i = threadIdx.x; i < N_BITS; i += blockDim.x) ztab[i] = zobrist_bit(i);
    __syncthreads();

    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wid = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (wid >= n_walkers) return;

    __shared__ signed char smem_X[WARPS_PER_BLOCK][M_LEN];
    __shared__ signed char smem_bestS[WARPS_PER_BLOCK][N_BITS];
    __shared__ short smem_C[WARPS_PER_BLOCK][M_LEN];
    __shared__ short smem_Dp[WARPS_PER_BLOCK][2 * M_LEN];
    __shared__ short smem_Gp[WARPS_PER_BLOCK][M_LEN];
    __shared__ unsigned int smem_bloom[WARPS_PER_BLOCK][BLOOM_WORDS];

    signed char* X = &smem_X[warp_in_block][0];
    signed char* bestS = &smem_bestS[warp_in_block][0];
    short* C = &smem_C[warp_in_block][0];
    short* Dp = &smem_Dp[warp_in_block][0];
    short* Gp = &smem_Gp[warp_in_block][0];
    unsigned int* bloom = &smem_bloom[warp_in_block][0];

    signed char* my_cur = cur_seqs + (size_t)wid * N_BITS;
    signed char* my_best = best_seqs + (size_t)wid * N_BITS;

    for (int i = lane; i < M_LEN; i += 32) {
        if (i >= 1 && i <= N_BITS) {
            signed char v = my_cur[i - 1];
            X[i] = v;
            bestS[i - 1] = v;
        } else {
            X[i] = 0;
        }
    }
    for (int i = lane; i < BLOOM_WORDS; i += 32) bloom[i] = 0u;
    __syncwarp();

    int T_lim[LAGS_PER_LANE];
    #pragma unroll
    for (int m = 0; m < LAGS_PER_LANE; m++) {
        int k = lane + (m << 5);
        T_lim[m] = (k > 0 && k < N_BITS) ? (target_psl - ((target_psl ^ (N_BITS - k)) & 1)) : 999999;
    }

    int local_Ep = 0, local_max = 0, local_vmass = 0;
    #pragma unroll
    for (int m = 0; m < M_PER_LANE; m++) {
        int k = lane + (m << 5);
        if (k < M_LEN) {
            int acc_c = 0;
            for (int u = 1; u + k <= N_BITS; u++) acc_c += (int)X[u] * (int)X[u + k];
            C[k] = (short)acc_c;
            if (k >= 1 && k < N_BITS) {
                int a = acc_c >= 0 ? acc_c : -acc_c;
                local_Ep += a * a;
                if (a > local_max) local_max = a;
                int tlim = target_psl - ((target_psl ^ (N_BITS - k)) & 1);
                if (a > tlim) local_vmass += (a - tlim);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < D2_PER_LANE; m++) {
        int s = lane + (m << 5);
        if (s < 2 * M_LEN) {
            int acc = 0;
            int u_lo = s - N_BITS; if (u_lo < 1) u_lo = 1;
            int u_hi = s - 1;      if (u_hi > N_BITS) u_hi = N_BITS;
            for (int u = u_lo; u <= u_hi; u++) acc += (int)X[u] * (int)X[s - u];
            Dp[s] = (short)acc;
        }
    }
    __syncwarp();

    #pragma unroll
    for (int m = 0; m < M_PER_LANE; m++) {
        int i = lane + (m << 5);
        if (i < M_LEN) {
            int agp = 0;
            for (int u = 1; u <= N_BITS; u++) {
                int d = i - u;
                int ad = d >= 0 ? d : -d;
                agp += (int)C[ad] * (int)X[u];
            }
            Gp[i] = (short)agp;
        }
    }
    __syncwarp();

    int cur_Ep = warp_reduce_sum_i32(local_Ep);
    int best_psl = warp_reduce_max(local_max);
    int best_vmass = warp_reduce_sum_i32(local_vmass);
    long long best_energy = (long long)cur_Ep;

    unsigned long long cur_hash = 0ULL;
    for (int j = lane; j < N_BITS; j += 32) {
        if (X[j + 1] > 0) cur_hash ^= ztab[j];
    }
    cur_hash = warp_reduce_xor_u64(cur_hash);
    if (lane == 0) bloom_insert(bloom, cur_hash);
    __syncwarp();

    unsigned long long rng = round_seed ^ ((unsigned long long)(wid + 1) * 0x9E3779B97F4A7C15ULL);
    xorshift64(rng);
    xorshift64(rng);

    int my_steps = (steps_per_round * N_BITS) / (N_BITS + 4);
    int shifts_taken = 0;
    int look_overrides = 0;
    int last_flip = -1;
    int planned_j = -1;
    int near_cap = target_psl + 1;
    int half_k = (N_BITS + 1) >> 1;
    unsigned long long evals = 0ULL;

    int pair_u = lane & 7;
    int pair_v = (pair_u + 1 + (lane >> 3)) & 7;
    if (pair_u > pair_v) { int tmp = pair_u; pair_u = pair_v; pair_v = tmp; }

    for (int step = 0; step < my_steps; step++) {
        unsigned long long rv = xorshift64(rng);
        int start = (int)(rv % (unsigned long long)N_BITS);

        int l_maxc = 0, l_half_bad = 0, l_catch_excess = 0;
        #pragma unroll
        for (int m = 0; m < LAGS_PER_LANE; m++) {
            int k = lane + (m << 5);
            if (k > 0 && k < N_BITS) {
                int a = (int)C[k]; if (a < 0) a = -a;
                if (a > l_maxc) l_maxc = a;
                if (k >= half_k && a > near_cap + 2) l_half_bad = 1;
                if (a > T_lim[m]) l_catch_excess += (a - T_lim[m]);
            }
        }
        int cur_max_c = warp_reduce_max(l_maxc);
        int skip_flip_catch = (cur_max_c > near_cap + 4) || (__any_sync(0xFFFFFFFFu, l_half_bad) != 0);

        if (!skip_flip_catch) {
            int vk[6], vsgn[6], vneed[6], n_viol = 0;
            #pragma unroll
            for (int m = 0; m < LAGS_PER_LANE; m++) {
                int k = lane + (m << 5);
                int ck = (k > 0 && k < N_BITS) ? (int)C[k] : 0;
                int ac = ck >= 0 ? ck : -ck;
                unsigned int mask = __ballot_sync(0xFFFFFFFFu, (k > 0 && k < N_BITS && ac > near_cap));
                while (mask != 0u && n_viol < 6) {
                    int src = __ffs(mask) - 1;
                    mask &= (mask - 1u);
                    int kk = src + (m << 5);
                    int ckk = (int)C[kk];
                    int ack = ckk >= 0 ? ckk : -ckk;
                    vk[n_viol] = kk; vsgn[n_viol] = (ckk >= 0) ? 1 : -1; vneed[n_viol] = ack - near_cap;
                    n_viol++;
                }
            }
            #pragma unroll
            for (int m = 0; m < LAGS_PER_LANE; m++) {
                int j = lane + (m << 5);
                int ok = (j < N_BITS) ? 1 : 0;
                if (ok) {
                    int p = j + 1; int xp = (int)X[p];
                    for (int u = 0; u < n_viol; u++) {
                        int kk = vk[u];
                        int xl = (p - kk >= 1) ? (int)X[p - kk] : 0;
                        int xr = (p + kk <= N_BITS) ? (int)X[p + kk] : 0;
                        if (2 * vsgn[u] * xp * (xl + xr) < vneed[u]) { ok = 0; break; }
                    }
                }
                unsigned int surv = __ballot_sync(0xFFFFFFFFu, ok != 0);
                while (surv != 0u) {
                    int src = __ffs(surv) - 1;
                    surv &= (surv - 1u);
                    int cj = src + (m << 5);
                    int cp = cj + 1; int xcp = (int)X[cp];
                    int cmx = 0, cvm = 0, cen = 0;
                    #pragma unroll
                    for (int mm = 0; mm < LAGS_PER_LANE; mm++) {
                        int k = lane + (mm << 5);
                        if (k > 0 && k < N_BITS) {
                            int xl = (cp - k >= 1) ? (int)X[cp - k] : 0;
                            int xr = (cp + k <= N_BITS) ? (int)X[cp + k] : 0;
                            int cn = (int)C[k] - 2 * xcp * (xl + xr);
                            int a = cn >= 0 ? cn : -cn;
                            if (a > cmx) cmx = a;
                            if (a > T_lim[mm]) cvm += (a - T_lim[mm]);
                            cen += a * a;
                        }
                    }
                    int w_psl = warp_reduce_max(cmx);
                    if (w_psl <= near_cap) {
                        int w_vm = warp_reduce_sum_i32(cvm);
                        int w_en = warp_reduce_sum_i32(cen);
                        if (w_psl < best_psl ||
                            (w_psl == best_psl && (w_vm < best_vmass || (w_vm == best_vmass && (long long)w_en < best_energy)))) {
                            best_psl = w_psl; best_vmass = w_vm; best_energy = (long long)w_en;
                            for (int idx = lane; idx < N_BITS; idx += 32) {
                                signed char v = X[idx + 1];
                                if (idx == cj) v = -v;
                                bestS[idx] = v;
                            }
                            __syncwarp();
                        }
                    }
                }
            }
        }

        // V19.7 Zero-Spill 32-Lane Two-Flip Side Catch (never alters walk, history, or RNG)
        if (dbl_v > 0) {
            int v_now = warp_reduce_sum_i32(l_catch_excess);
            if (best_psl > target_psl && cur_max_c <= target_psl + 8 && v_now <= dbl_v) {
                saw_double_catch(lane, X, C, Dp, Gp, target_psl, dbl_lo, dbl_hi,
                                 bestS, best_psl, best_vmass, best_energy);
            }
        }

        int best_move_type = 0;
        int best_move_param = -1;
        int best_move_Ep = 0x3FFFFFFF;
        unsigned long long best_move_hash = cur_hash;
        int used_plan = 0;

        // V19.3 Exact Downhill Forecast Reuse (skip full N+4 rank when planned step is downhill & safe)
        if (planned_j >= 0 && cur_max_c > near_cap + 2) {
            unsigned long long ph = cur_hash ^ ztab[planned_j];
            if (!bloom_contains(bloom, ph)) {
                int pp = planned_j + 1;
                int pxp = (int)X[pp];
                best_move_type = 0;
                best_move_param = planned_j;
                best_move_Ep = cur_Ep + 4 * (2 * N_BITS - 2 + (int)Dp[2 * pp] - pxp * (int)Gp[pp]);
                best_move_hash = ph;
                used_plan = 1;
            }
        }
        planned_j = -1;

        if (!used_plan) {
        unsigned int keys[LAGS_PER_LANE];
        unsigned int local_min = 0xFFFFFFFFu;
        #pragma unroll
        for (int m = 0; m < LAGS_PER_LANE; m++) {
            int j = lane + (m << 5);
            if (j < N_BITS && j != last_flip) {
                int p = j + 1;
                int xp = (int)X[p];
                int ep_new = cur_Ep + 4 * (2 * N_BITS - 2 + (int)Dp[2 * p] - xp * (int)Gp[p]);
                int rot = j - start;
                if (rot < 0) rot += N_BITS;
                unsigned int k = ((unsigned int)ep_new << 9) | (unsigned int)rot;
                keys[m] = k;
                if (k < local_min) local_min = k;
            } else {
                keys[m] = 0xFFFFFFFFu;
            }
        }

        unsigned int win_flip_key = 0xFFFFFFFFu;
        while (true) {
            unsigned int wk = warp_reduce_min_u32(local_min);
            if (wk == 0xFFFFFFFFu) break;
            int wrot = (int)(wk & 511u);
            int wj = start + wrot;
            if (wj >= N_BITS) wj -= N_BITS;
            unsigned long long nh = cur_hash ^ ztab[wj];
            if (!bloom_contains(bloom, nh)) {
                win_flip_key = wk;
                best_move_param = wj;
                best_move_Ep = (int)(wk >> 9);
                best_move_hash = nh;
                break;
            }
            local_min = 0xFFFFFFFFu;
            #pragma unroll
            for (int m = 0; m < LAGS_PER_LANE; m++) {
                if (keys[m] == wk) keys[m] = 0xFFFFFFFFu;
                if (keys[m] < local_min) local_min = keys[m];
            }
        }

        int sep[4];
        if (cur_max_c > near_cap + 2) {
            {
                int q = 1, b = N_BITS + 1, t = N_BITS + 2;
                int a = (int)X[q];
                int ep_b = cur_Ep + 4 * N_BITS - 2 - 2 * a * (int)Gp[q];
                int ep_d = 2 * ((int)Gp[b] - a * (int)Dp[t]);
                sep[0] = ep_b - ep_d; sep[1] = ep_b + ep_d;
            }
            {
                int q = N_BITS, b = 0, t = N_BITS;
                int a = (int)X[q];
                int ep_b = cur_Ep + 4 * N_BITS - 2 - 2 * a * (int)Gp[q];
                int ep_d = 2 * ((int)Gp[b] - a * (int)Dp[t]);
                sep[2] = ep_b - ep_d; sep[3] = ep_b + ep_d;
            }
        } else {
            int x_first = (int)X[1], x_last = (int)X[N_BITS];
            int lm0 = 0, lm1 = 0, rm0 = 0, rm1 = 0;
            int lv0 = 0, lv1 = 0, rv0 = 0, rv1 = 0;
            int le0 = 0, le1 = 0, re0 = 0, re1 = 0;
            #pragma unroll
            for (int m = 0; m < LAGS_PER_LANE; m++) {
                int k = lane + (m << 5);
                if (k > 0 && k < N_BITS) {
                    int ck = (int)C[k]; int tlim = T_lim[m];
                    int lb = ck - x_first * (int)X[1 + k];
                    int lin = (int)X[N_BITS + 1 - k];
                    int a0 = lb - lin; if (a0 < 0) a0 = -a0;
                    int a1 = lb + lin; if (a1 < 0) a1 = -a1;
                    if (a0 > lm0) lm0 = a0; if (a1 > lm1) lm1 = a1;
                    if (a0 > tlim) lv0 += (a0 - tlim); if (a1 > tlim) lv1 += (a1 - tlim);
                    le0 += a0 * a0; le1 += a1 * a1;

                    int rb = ck - x_last * (int)X[N_BITS - k];
                    int rin = (int)X[k];
                    int b0 = rb - rin; if (b0 < 0) b0 = -b0;
                    int b1 = rb + rin; if (b1 < 0) b1 = -b1;
                    if (b0 > rm0) rm0 = b0; if (b1 > rm1) rm1 = b1;
                    if (b0 > tlim) rv0 += (b0 - tlim); if (b1 > tlim) rv1 += (b1 - tlim);
                    re0 += b0 * b0; re1 += b1 * b1;
                }
            }
            int sp[4], sv[4];
            sp[0]  = warp_reduce_max(lm0);     sp[1]  = warp_reduce_max(lm1);
            sp[2]  = warp_reduce_max(rm0);     sp[3]  = warp_reduce_max(rm1);
            sep[0] = warp_reduce_sum_i32(le0); sep[1] = warp_reduce_sum_i32(le1);
            sep[2] = warp_reduce_sum_i32(re0); sep[3] = warp_reduce_sum_i32(re1);
            if (sp[0] <= near_cap || sp[1] <= near_cap || sp[2] <= near_cap || sp[3] <= near_cap) {
                sv[0] = warp_reduce_sum_i32(lv0); sv[1] = warp_reduce_sum_i32(lv1);
                sv[2] = warp_reduce_sum_i32(rv0); sv[3] = warp_reduce_sum_i32(rv1);
                for (int sc = 0; sc < 4; sc++) {
                    if (sp[sc] <= near_cap) {
                        if (sp[sc] < best_psl ||
                            (sp[sc] == best_psl && (sv[sc] < best_vmass || (sv[sc] == best_vmass && (long long)sep[sc] < best_energy)))) {
                            best_psl = sp[sc]; best_vmass = sv[sc]; best_energy = (long long)sep[sc];
                            int sdir = sc >> 1; int sz = (sc & 1) ? 1 : -1;
                            if (sdir == 0) {
                                for (int idx = lane; idx < N_BITS; idx += 32)
                                    bestS[idx] = (idx < N_BITS - 1) ? X[idx + 2] : (signed char)sz;
                            } else {
                                for (int idx = lane; idx < N_BITS; idx += 32)
                                    bestS[idx] = (idx == 0) ? (signed char)sz : X[idx];
                            }
                            __syncwarp();
                        }
                    }
                }
            }
        }

        for (int sc = 0; sc < 4; sc++) {
            if (sep[sc] < best_move_Ep) {
                int sdir = sc >> 1; int sz = (sc & 1) ? 1 : -1;
                unsigned long long sh = (sdir == 0) ? hash_left_shift(X, ztab, lane, sz) : hash_right_shift(X, ztab, lane, sz);
                if (!bloom_contains(bloom, sh)) {
                    best_move_type = 1 + sdir;
                    best_move_param = sz;
                    best_move_Ep = sep[sc];
                    best_move_hash = sh;
                }
            }
        }

        // V19 Exact O(1) 2-Flip Lookahead (band=320, 75% future weight, 8 lane minima, 28 parallel lanes)
        if (best_move_type == 0 && best_move_param >= 0) {
            int e_cap = best_move_Ep + 320;
            unsigned int cand_min = (local_min == win_flip_key) ? 0xFFFFFFFFu : local_min;
            unsigned int my_slot_key = (lane == 0) ? win_flip_key : 0xFFFFFFFFu;
            int n_slots = 1;

            #pragma unroll
            for (int r = 1; r < 8; r++) {
                unsigned int mk = warp_reduce_min_u32(cand_min);
                if (mk == 0xFFFFFFFFu || (int)(mk >> 9) > e_cap) break;
                if (lane == r) my_slot_key = mk;
                if (cand_min == mk) cand_min = 0xFFFFFFFFu;
                n_slots = r + 1;
            }

            if (n_slots >= 3) {
                int my_sj = -1, my_sEp = 0, my_s_ok = 0;
                if (lane < n_slots && my_slot_key != 0xFFFFFFFFu) {
                    int srot = (int)(my_slot_key & 511u);
                    int sj = start + srot;
                    if (sj >= N_BITS) sj -= N_BITS;
                    my_sj = sj;
                    my_sEp = (int)(my_slot_key >> 9);
                    my_s_ok = (lane == 0) ? 1 : (!bloom_contains(bloom, cur_hash ^ ztab[sj]));
                }
                unsigned int adm_mask = __ballot_sync(0xFFFFFFFFu, my_s_ok != 0);

                int ju  = __shfl_sync(0xFFFFFFFFu, my_sj, pair_u);
                int jv  = __shfl_sync(0xFFFFFFFFu, my_sj, pair_v);
                int Epu = __shfl_sync(0xFFFFFFFFu, my_sEp, pair_u);
                int Epv = __shfl_sync(0xFFFFFFFFu, my_sEp, pair_v);

                unsigned int pair_score_key = 0xFFFFFFFFu;
                int chosen_slot = -1, chosen_j = -1, chosen_Ep = 0;
                int chosen_j2 = -1, chosen_d2 = 1;

                if (lane < 28 && pair_v < n_slots && ju >= 0 && jv >= 0) {
                    int u_ok = (int)((adm_mask >> pair_u) & 1u);
                    int v_ok = (int)((adm_mask >> pair_v) & 1u);
                    if (u_ok || v_ok) {
                        unsigned long long h_pair = cur_hash ^ ztab[ju] ^ ztab[jv];
                        if (!bloom_contains(bloom, h_pair)) {
                            int pi = ju + 1, pj = jv + 1;
                            int xi = (int)X[pi], xj = (int)X[pj];
                            int d = pi - pj; if (d < 0) d = -d;
                            int idx_a = 2 * pj - pi, idx_b = 2 * pi - pj;
                            int x_2j_i = (idx_a >= 1 && idx_a <= N_BITS) ? (int)X[idx_a] : 0;
                            int x_2i_j = (idx_b >= 1 && idx_b <= N_BITS) ? (int)X[idx_b] : 0;
                            int qI = 2 * xi * xj * (2 * (int)C[d] + (int)Dp[pi + pj])
                                   - 4 * (xi * x_2j_i + xj * x_2i_j) - 8;
                            int Ru = (Epu - cur_Ep) >> 2;
                            int Rv = (Epv - cur_Ep) >> 2;
                            int R1, R2;
                            if (u_ok) { chosen_slot = pair_u; chosen_j = ju; chosen_Ep = Epu; R1 = Ru; R2 = Rv; chosen_j2 = jv; }
                            else      { chosen_slot = pair_v; chosen_j = jv; chosen_Ep = Epv; R1 = Rv; R2 = Ru; chosen_j2 = ju; }
                            chosen_d2 = R2 + qI;
                            int sc_val = 4 * R1 + 3 * (R2 + qI);
                            unsigned int biased = (unsigned int)(sc_val + 4194304);
                            pair_score_key = (biased << 8) | ((unsigned int)chosen_slot << 5) | (unsigned int)lane;
                        }
                    }
                }

                unsigned int best_pk = warp_reduce_min_u32(pair_score_key);
                if (best_pk != 0xFFFFFFFFu) {
                    int win_lane = (int)(best_pk & 31u);
                    int new_j  = __shfl_sync(0xFFFFFFFFu, chosen_j, win_lane);
                    int new_Ep = __shfl_sync(0xFFFFFFFFu, chosen_Ep, win_lane);
                    int new_j2 = __shfl_sync(0xFFFFFFFFu, chosen_j2, win_lane);
                    int new_d2 = __shfl_sync(0xFFFFFFFFu, chosen_d2, win_lane);
                    if (new_d2 <= 0) planned_j = new_j2;
                    if (new_j != best_move_param) look_overrides++;
                    best_move_param = new_j;
                    best_move_Ep = new_Ep;
                    best_move_hash = cur_hash ^ ztab[new_j];
                }
            }
        }
        } // end if (!used_plan)

        evals += (unsigned long long)(N_BITS + 4); // equivalent V19 steps-worth of work for apples-to-apples rate

        if (best_move_type == 0) {
            if (best_move_param < 0) break;
            int p = best_move_param + 1;
            apply_edit(lane, X, C, Dp, Gp, p, -2 * (int)X[p]);
            last_flip = best_move_param;
        } else {
            apply_slide(lane, X, C, Dp, Gp, best_move_type - 1, best_move_param);
            shifts_taken++;
            last_flip = -1;
        }

        cur_Ep = best_move_Ep;
        cur_hash = best_move_hash;
        if (lane == 0) bloom_insert(bloom, cur_hash);
        __syncwarp();
    }

    for (int j = lane; j < N_BITS; j += 32) my_best[j] = bestS[j];
    if (lane == 0) {
        out_res[wid].best_psl = best_psl;
        out_res[wid].best_vmass = best_vmass;
        out_res[wid].shifts_taken = shifts_taken;
        out_res[wid].look_overrides = look_overrides;
        out_res[wid].best_energy = best_energy;
        out_res[wid].evals = evals;
    }
}

static inline uint64_t splitmix64_cpu(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static void eval_exact_cpu(const signed char* seq, int n, int target, int& psl, int& vmass, long long& energy, int& peaks) {
    psl = 0; vmass = 0; energy = 0; peaks = 0;
    for (int k = 1; k < n; k++) {
        int c = 0;
        for (int i = 0; i < n - k; i++) c += (int)seq[i] * (int)seq[i + k];
        int a = c >= 0 ? c : -c;
        if (a > psl) psl = a;
        int is_tight = ((target ^ (n - k)) & 1) != 0;
        int tlim = target - (is_tight ? 1 : 0);
        if (a > tlim) vmass += (a - tlim);
        if (a > target) peaks++;
        energy += (long long)a * (long long)a;
    }
}

static std::string seq_to_hex(const signed char* seq, int n) {
    int pad = (4 - (n % 4)) % 4;
    int total = n + pad;
    std::string out;
    out.reserve(total / 4);
    const char* hex = "0123456789abcdef";
    for (int chunk = 0; chunk < total; chunk += 4) {
        int nib = 0;
        for (int b = 0; b < 4; b++) {
            int idx = chunk + b;
            int bit = (idx < pad) ? 0 : (seq[idx - pad] > 0 ? 1 : 0);
            nib = (nib << 1) | bit;
        }
        out.push_back(hex[nib]);
    }
    return out;
}

static uint64_t canonical_sym_hash(const signed char* seq, int n) {
    uint64_t best[8] = {0};
    for (int sym = 0; sym < 8; sym++) {
        bool rev = (sym & 1) != 0;
        bool neg = (sym & 2) != 0;
        bool alt = (sym & 4) != 0;
        uint64_t w[8] = {0};
        for (int i = 0; i < n; i++) {
            int j = rev ? (n - 1 - i) : i;
            signed char v = seq[j];
            if (neg) v = -v;
            if (alt && (i & 1)) v = -v;
            if (v > 0) w[i >> 6] |= (1ULL << (i & 63));
        }
        bool less = (sym == 0);
        if (!less) {
            for (int k = 0; k < 8; k++) {
                if (w[k] != best[k]) { less = (w[k] < best[k]); break; }
            }
        }
        if (less) memcpy(best, w, sizeof(best));
    }
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int k = 0; k < 8; k++) h = splitmix64_cpu(h ^ best[k]);
    return h;
}

int main(int argc, char** argv) {
    int target = 9;
    double seconds = 18000.0;
    int steps = 6400;
    int bpsm = 6;
    int dbl_v = 36;
    int dbl_lo = 444;
    int dbl_hi = 652;
    bool stop_on_record = true;
    std::string out_dir = "/content/colab_results";
    std::string tag = "colab_v19";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--target" && i + 1 < argc) target = atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = atof(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--bpsm" && i + 1 < argc) bpsm = atoi(argv[++i]);
        else if (a == "--dbl-v" && i + 1 < argc) dbl_v = atoi(argv[++i]);
        else if (a == "--dbl-lo" && i + 1 < argc) dbl_lo = atoi(argv[++i]);
        else if (a == "--dbl-hi" && i + 1 < argc) dbl_hi = atoi(argv[++i]);
        else if (a == "--stop-on-record") stop_on_record = true;
        else if (a == "--no-stop") stop_on_record = false;
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int sm_count = prop.multiProcessorCount;
    int n_blocks = sm_count * bpsm;
    int n_walkers = n_blocks * WARPS_PER_BLOCK;

    printf("[Colab V19.7 Lookahead+Slide+Reuse+Flip+Ztab+FIFO256+DblCatch] GPU: %s (sm_%d%d, %d SMs) | N=%d | Target PSL<=%d | Walkers=%d (%dx%d) | Burst=%d | Dbl(V=%d,LO=%d,HI=%d)\n",
           prop.name, prop.major, prop.minor, sm_count, N_BITS, target, n_walkers, bpsm, WARPS_PER_BLOCK, steps, dbl_v, dbl_lo, dbl_hi);
    fflush(stdout);

    std::vector<signed char> h_cur((size_t)n_walkers * N_BITS);
    std::vector<signed char> h_best((size_t)n_walkers * N_BITS);
    std::vector<V19Result> h_res(n_walkers);

    signed char *d_cur = nullptr, *d_best = nullptr;
    V19Result *d_res = nullptr;
    cudaMalloc(&d_cur, h_cur.size());
    cudaMalloc(&d_best, h_best.size());
    cudaMalloc(&d_res, h_res.size() * sizeof(V19Result));

    uint64_t rng = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count()
                 ^ ((uint64_t)N_BITS * 0x9E3779B97F4A7C15ULL) ^ 0xC01AB1900DC0DEULL;

    std::unordered_set<uint64_t> seen_rec, seen_near;
    int global_best_psl = 999, global_best_v = 999;
    long long global_best_e = 1LL << 60;
    std::string global_best_hex;
    uint64_t total_evals = 0, total_rec = 0, near_le5 = 0, near_le3 = 0, near_le1 = 0;

    std::string rec_path = out_dir + "/colab_RECORD_HITS_n" + std::to_string(N_BITS) + "_t" + std::to_string(target) + ".txt";
    std::string stat_path = out_dir + "/status_" + tag + ".txt";

    auto t0 = std::chrono::steady_clock::now();
    uint64_t round = 0;
    bool hit_stop = false;

    while (!hit_stop) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= seconds) break;
        round++;

        for (size_t i = 0; i < h_cur.size(); i++) {
            rng = splitmix64_cpu(rng);
            h_cur[i] = (rng & 1ULL) ? 1 : -1;
        }
        cudaMemcpy(d_cur, h_cur.data(), h_cur.size(), cudaMemcpyHostToDevice);
        uint64_t rseed = splitmix64_cpu(rng ^ (round * 0x517CC1B727220A95ULL));
        blackwell_v19_kernel<<<n_blocks, WARPS_PER_BLOCK * 32>>>(
            d_cur, d_best, d_res, n_walkers, target, steps, rseed, dbl_v, dbl_lo, dbl_hi
        );
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA ERROR: %s\n", cudaGetErrorString(err));
            return 2;
        }
        cudaMemcpy(h_res.data(), d_res, h_res.size() * sizeof(V19Result), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_best.data(), d_best, h_best.size(), cudaMemcpyDeviceToHost);

        if (round == 1) {
            for (int w = 0; w < n_walkers; w++) {
                int cp, cv, pk; long long ce;
                eval_exact_cpu(&h_best[(size_t)w * N_BITS], N_BITS, target, cp, cv, ce, pk);
                if (cp != h_res[w].best_psl || cv != h_res[w].best_vmass || ce != h_res[w].best_energy) {
                    fprintf(stderr, "GPU/CPU MISMATCH walker=%d gpu=(%d,%d,%lld) cpu=(%d,%d,%lld)\n",
                            w, h_res[w].best_psl, h_res[w].best_vmass, h_res[w].best_energy, cp, cv, ce);
                    return 3;
                }
            }
            printf("[VERIFY] Passed 100%% exact GPU==CPU integer check across all %d walkers!\n", n_walkers);
            fflush(stdout);
        }

        for (int w = 0; w < n_walkers; w++) {
            const V19Result& r = h_res[w];
            total_evals += r.evals;
            if (r.best_psl <= target + 1) {
                const signed char* seq = &h_best[(size_t)w * N_BITS];
                int cp, cv, pk; long long ce;
                eval_exact_cpu(seq, N_BITS, target, cp, cv, ce, pk);
                if (cp != r.best_psl || cv != r.best_vmass || ce != r.best_energy) {
                    fprintf(stderr, "EXACT VERIFY FAIL!\n"); return 4;
                }
                double f_val = (double)(N_BITS * N_BITS) / (2.0 * (double)ce);
                uint64_t sym_h = canonical_sym_hash(seq, N_BITS);

                if (cp < global_best_psl || (cp == global_best_psl && (cv < global_best_v || (cv == global_best_v && ce < global_best_e)))) {
                    global_best_psl = cp; global_best_v = cv; global_best_e = ce;
                    global_best_hex = seq_to_hex(seq, N_BITS);
                }

                if (cp <= target) {
                    if (seen_rec.insert(sym_h).second) {
                        total_rec++;
                        std::string hx = seq_to_hex(seq, N_BITS);
                        printf("\n*** TARGET HIT PSL<=%d (#%llu): N=%d PSL=%d V=%d E=%lld F=%.4f shifts=%d ov=%d hex=%s ***\n",
                               target, (unsigned long long)total_rec, N_BITS, cp, cv, ce, f_val, r.shifts_taken, r.look_overrides, hx.c_str());
                        fflush(stdout);
                        FILE* rf = fopen(rec_path.c_str(), "a");
                        if (rf) {
                            fprintf(rf, "%s N=%d PSL=%d V_%d=%d E=%lld F=%.4f shifts=%d ov=%d gpu=%s tag=%s\n",
                                    hx.c_str(), N_BITS, cp, target, cv, ce, f_val, r.shifts_taken, r.look_overrides, prop.name, tag.c_str());
                            fclose(rf);
                        }
                        if (stop_on_record) hit_stop = true;
                    }
                } else if (cp == target + 1 && seen_near.insert(sym_h).second) {
                    if (pk <= 5) near_le5++;
                    if (pk <= 3) near_le3++;
                    if (pk <= 1) near_le1++;
                }
            }
        }

        if (round == 1 || round % 100 == 0 || hit_stop) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (dt < 1e-6) dt = 1e-6;
            double rate_b = (double)total_evals / dt / 1e9;
            printf("[R%05llu | %7.1fs | %.2fB ev/s | %.3fT tot | REC=%llu | uniq=%zu | <=5:%llu <=3:%llu <=1:%llu] BEST: PSL=%d V_%d=%d hex=%s\n",
                   (unsigned long long)round, dt, rate_b, (double)total_evals / 1e12,
                   (unsigned long long)total_rec, seen_near.size(),
                   (unsigned long long)near_le5, (unsigned long long)near_le3, (unsigned long long)near_le1,
                   global_best_psl, target, global_best_v, global_best_hex.c_str());
            fflush(stdout);
            FILE* sf = fopen(stat_path.c_str(), "w");
            if (sf) {
                fprintf(sf, "gpu=%s N=%d target=%d round=%llu dt=%.1f rate_B=%.2f total_T=%.3f rec=%llu uniq=%zu le5=%llu le3=%llu le1=%llu best_psl=%d best_v=%d best_hex=%s\n",
                        prop.name, N_BITS, target, (unsigned long long)round, dt, rate_b, (double)total_evals / 1e12,
                        (unsigned long long)total_rec, seen_near.size(),
                        (unsigned long long)near_le5, (unsigned long long)near_le3, (unsigned long long)near_le1,
                        global_best_psl, global_best_v, global_best_hex.c_str());
                fclose(sf);
            }
        }
    }

    printf("DONE Colab V19: N=%d target=%d total_evals=%.3e rec=%llu best_PSL=%d best_V=%d hex=%s\n",
           N_BITS, target, (double)total_evals, (unsigned long long)total_rec, global_best_psl, global_best_v, global_best_hex.c_str());
    fflush(stdout);
    cudaFree(d_cur); cudaFree(d_best); cudaFree(d_res);
    return 0;
}
