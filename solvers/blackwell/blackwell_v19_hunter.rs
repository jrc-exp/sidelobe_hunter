// ============================================================================
// BLACKWELL V19: EXACT O(1) 2-FLIP LOOKAHEAD (28-LANE PARALLEL)
//                + INTERLEAVED 3-LOAD ROLLING BLOOM + ALGEBRAIC O(N) L2 + 4 SHIFTS
// ============================================================================
// Combines the complete V19.10 algebraic + lookahead GPU solver stack:
//   1. O(N) algebraic polynomial-delta L2 (C, D_+, G_+) with Fused D+G apply_edit
//   2. 4-End-Shift Teleport moves with O(1) shift energy & exact catch when max|C|<=T+3
//   3. Native sm_120 redux.sync warp reductions + half-lag k>=ceil(N/2) skip
//   4. Interleaved 2-bank rolling Bloom filter (3 loads instead of 6, epoch=384, 1 KiB/warp)
//   5. Lazy Bloom probing (last_flip inverse skip + uniform winner check)
//   6. Exact O(1) 2-Flip Lookahead (I_ij = 8 xi xj (2C[|i-j|]+D[i+j]) - 16(xi x[2j-i]+xj x[2i-j]) - 32):
//      extracts lowest 8 lane minima within +320 of best flip, evaluates all 28 unordered pairs
//      in parallel across lanes 0..27 with 75% future weight 4*dEi + 3*(dEj + Iij), checks
//      both 1st and 2nd state hashes in Interleaved Bloom, and commits ONLY the 1st flip
//
// Build:
//   rustc -O -C target-cpu=native solvers/blackwell/blackwell_v19_hunter.rs -o blackwell_v19_hunter.exe
// ============================================================================

#![allow(non_snake_case, dead_code, unused_variables)]

use std::collections::HashSet;
use std::env;
use std::ffi::{c_char, c_void, CString};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    fn SetDllDirectoryA(lpPathName: *const c_char) -> i32;
}

type CuInitFn = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, i32, i32) -> i32;
type CuDeviceGetAttrFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxSyncFn = unsafe extern "C" fn() -> i32;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleGetFnFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void,
) -> i32;

type NvrtcCreateProgFn = unsafe extern "C" fn(*mut *mut c_void, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char) -> i32;
type NvrtcCompileProgFn = unsafe extern "C" fn(*mut c_void, i32, *const *const c_char) -> i32;
type NvrtcGetLogSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcGetPtxSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> i32;
type NvrtcGetPtxFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32;
type NvrtcDestroyProgFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;

unsafe fn load_sym<T>(h: *mut c_void, name: &str) -> T {
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(h, c.as_ptr());
    assert!(!p.is_null(), "Missing CUDA/NVRTC symbol: {}", name);
    std::mem::transmute_copy(&p)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct V19Result {
    best_psl: i32,
    best_vmass: i32,
    shifts_taken: i32,
    look_overrides: i32,
    best_energy: i64,
    evals: u64,
}

const CUDA_SRC: &str = r#"
#ifndef N_BITS
#define N_BITS 238
#endif

#ifndef WARPS_PER_BLOCK
#define WARPS_PER_BLOCK 4
#endif

#ifndef REUSE_DOWNHILL
#define REUSE_DOWNHILL 0
#endif

#define M_LEN (N_BITS + 2)
#define LAGS_PER_LANE ((N_BITS + 31) / 32)
#define M_PER_LANE ((M_LEN + 31) / 32)
#define D2_PER_LANE ((2 * M_LEN + 31) / 32)
#ifndef BLOOM_WORDS
#define BLOOM_WORDS 256
#endif
#define ROLL_MASK 4095u
#define ROLL_EPOCH 384

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ unsigned long long zobrist_bit(int i) {
    return splitmix64((unsigned long long)(i + 1) * 0xD1B54A32D192ED03ULL);
}

#if FIFO_TAGS
// 1-load 3x10-bit FIFO tag table: 1 shared load, no epoch clearing
__device__ __forceinline__ unsigned int saw_tag(unsigned long long h) {
    unsigned int t = (unsigned int)(h >> 54);
    return t == 0 ? 1u : t;
}

__device__ __forceinline__ int bloom_contains(const unsigned int* tab, unsigned long long h) {
    const unsigned int ones = 1u | (1u << 10) | (1u << 20);
    unsigned int v = tab[(unsigned int)h & (BLOOM_WORDS - 1u)] ^ (saw_tag(h) * ones);
    return ((v - ones) & ~v & (ones << 9)) != 0;
}

__device__ __forceinline__ void bloom_insert(unsigned int* tab, int, unsigned long long h) {
    unsigned int slot = (unsigned int)h & (BLOOM_WORDS - 1u);
    tab[slot] = (tab[slot] << 10) | saw_tag(h);
}
#else
// Interleaved 2-bank rolling Bloom filter: 3 loads instead of 6, same 1 KiB
__device__ __forceinline__ int bloom_contains(const unsigned int* bloom, unsigned long long h) {
    unsigned int b1 = (unsigned int)(h & ROLL_MASK);
    unsigned int b2 = (unsigned int)((h >> 17) & ROLL_MASK);
    unsigned int b3 = (unsigned int)((h >> 35) & ROLL_MASK);
    unsigned int a = bloom[b1 >> 4] >> ((b1 & 15u) << 1);
    unsigned int b = bloom[b2 >> 4] >> ((b2 & 15u) << 1);
    unsigned int c = bloom[b3 >> 4] >> ((b3 & 15u) << 1);
    return (a & b & c & 3u) != 0u;
}

__device__ __forceinline__ void bloom_insert(unsigned int* bloom, int cur_bank, unsigned long long h) {
    unsigned int b1 = (unsigned int)(h & ROLL_MASK);
    unsigned int b2 = (unsigned int)((h >> 17) & ROLL_MASK);
    unsigned int b3 = (unsigned int)((h >> 35) & ROLL_MASK);
    bloom[b1 >> 4] |= 1u << (((b1 & 15u) << 1) + (unsigned int)cur_bank);
    bloom[b2 >> 4] |= 1u << (((b2 & 15u) << 1) + (unsigned int)cur_bank);
    bloom[b3 >> 4] |= 1u << (((b3 & 15u) << 1) + (unsigned int)cur_bank);
}
#endif

__device__ __forceinline__ unsigned long long xorshift64(unsigned long long &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

__device__ __forceinline__ int warp_reduce_max(int v) {
    return __reduce_max_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    return __reduce_add_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ unsigned long long warp_reduce_xor_u64(unsigned long long v) {
    unsigned int lo = __reduce_xor_sync(0xFFFFFFFFu, (unsigned int)v);
    unsigned int hi = __reduce_xor_sync(0xFFFFFFFFu, (unsigned int)(v >> 32));
    return ((unsigned long long)hi << 32) | (unsigned long long)lo;
}

#if HASH_SHARED
#define ZBIT(idx) (ztab[(idx)])
__device__ __forceinline__ unsigned long long hash_left_shift(const unsigned long long* ztab, const signed char* X, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane; j < N_BITS - 1; j += 32) {
        if (X[j + 2] > 0) h ^= ztab[j];
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= ztab[N_BITS - 1];
    return h;
}

__device__ __forceinline__ unsigned long long hash_right_shift(const unsigned long long* ztab, const signed char* X, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane + 1; j < N_BITS; j += 32) {
        if (X[j] > 0) h ^= ztab[j];
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= ztab[0];
    return h;
}
#else
#define ZBIT(idx) (zobrist_bit(idx))
__device__ __forceinline__ unsigned long long hash_left_shift(const signed char* X, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane; j < N_BITS - 1; j += 32) {
        if (X[j + 2] > 0) h ^= zobrist_bit(j);
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= zobrist_bit(N_BITS - 1);
    return h;
}

__device__ __forceinline__ unsigned long long hash_right_shift(const signed char* X, int lane, int z) {
    unsigned long long h = 0ULL;
    for (int j = lane + 1; j < N_BITS; j += 32) {
        if (X[j] > 0) h ^= zobrist_bit(j);
    }
    h = warp_reduce_xor_u64(h);
    if (z > 0) h ^= zobrist_bit(0);
    return h;
}
#endif

// Fused D+G O(N) point edit for Pure L2: X'[p] = X[p] + a
// When FUSED_FLIP=1: fuses C update into the single read pass,
// deleting the entire second X/C read loop and 1 warp barrier on every accepted flip
__device__ __forceinline__ void apply_edit(
    int lane,
    signed char* X,
    short* C,
    short* Dp,
    short* Gp,
    int p,
    int a
) {
#if FUSED_FLIP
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
#else
    int a2 = a * a;
    #pragma unroll
    for (int m = 0; m < M_PER_LANE; m++) {
        int i = lane + (m << 5);
        if (i < M_LEN) {
            int d = i - p;
            int ad = d >= 0 ? d : -d;
            int cd = (int)C[ad];
            int idx2 = 2 * p - i;
            int x2pi = (idx2 >= 0 && idx2 < M_LEN) ? (int)X[idx2] : 0;
            int xi = (int)X[i];
            int j = i + p;
            int dp = (int)Dp[j] + 2 * a * xi + ((i == p) ? a2 : 0);
            Dp[j] = (short)dp;
            Gp[i] = (short)((int)Gp[i] + a * (2 * cd + dp) + a2 * x2pi);
        }
    }
    __syncwarp();

    #pragma unroll
    for (int m = 0; m < M_PER_LANE; m++) {
        int k = lane + (m << 5);
        if (k < M_LEN) {
            int xpk = (p + k < M_LEN) ? (int)X[p + k] : 0;
            int xmk = (p - k >= 0) ? (int)X[p - k] : 0;
            C[k] = (short)((int)C[k] + a * (xpk + xmk) + ((k == 0) ? a2 : 0));
        }
    }
    __syncwarp();

    if (lane == 0) {
        X[p] = (signed char)((int)X[p] + a);
    }
    __syncwarp();
#endif
}

// Single-pass fused slide: 1 read pass + 1 writeback pass, 7 fewer barriers
__device__ __forceinline__ void apply_slide(
    int lane,
    signed char* X,
    short* C,
    short* Dp,
    short* Gp,
    int dir,
    int z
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

#if MASK_SINGLE > 0 || SAW_MASK_PAIR > 0
// Common bit-parallel funnel-shift helpers
__device__ __forceinline__ unsigned int saw_valid_word(int lane) {
    int length = N_BITS - 32 * lane;
    return length <= 0 ? 0u : length >= 32 ? 0xffffffffu : (1u << length) - 1u;
}

__device__ __forceinline__ unsigned int saw_sign_word(int lane, const signed char* x) {
    unsigned int word = 0;
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        int i = lane + 32 * b;
        unsigned int v = __ballot_sync(0xffffffffu, i < N_BITS && x[i + 1] > 0);
        if (lane == b) word = v;
    }
    return word;
}

__device__ __forceinline__ unsigned int saw_site_mask(
    int lane, unsigned int word, int k, int c, int need
) {
    const unsigned int full = 0xffffffffu;
    int b = k >> 5;
    unsigned int l0 = __shfl_sync(full, word, (lane - b) & 31);
    unsigned int l1 = __shfl_sync(full, word, (lane - b - 1) & 31);
    unsigned int r0 = __shfl_sync(full, word, (lane + b) & 31);
    unsigned int r1 = __shfl_sync(full, word, (lane + b + 1) & 31);
    unsigned int yl = __funnelshift_l(l1, l0, k & 31);
    unsigned int yr = __funnelshift_r(r0, r1, k & 31);
    int left = k - 32 * lane, right = N_BITS - k - 32 * lane;
    unsigned int a = left <= 0 ? full : left >= 32 ? 0u : full << left;
    unsigned int bmask = right <= 0 ? 0u : right >= 32 ? full : (1u << right) - 1u;
    unsigned int expected = word ^ (c < 0 ? full : 0u);
    unsigned int bad_l = (expected ^ yl) & a;
    unsigned int bad_r = (expected ^ yr) & bmask;
    if (need > 0) return (need == 2 ? a & bmask : a | bmask) & ~(bad_l | bad_r);
    unsigned int bad = bad_l & bad_r;
    if (need == 0) bad |= (bad_l & ~bmask) | (bad_r & ~a);
    return ~bad;
}
#endif

#if SAW_PAIR_V > 0
// exact zero-spill 32-lane two-flip side catch:
// Cheapest surviving site per lane + 4-ballot bitmask partner pruning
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

#if SAW_MASK_PAIR > 0
__device__ __forceinline__ bool saw_pair_candidates(
    int lane, const signed char* x, const short* c, const short* d, const short* g,
    int target, int hi, unsigned int& live, int& saved, int& count
) {
    const unsigned int full = 0xffffffffu;
    unsigned int row = saw_valid_word(lane);
    unsigned int signs = saw_sign_word(lane, x);
#if SAW_MASK_PAIR == 1
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        int j = 1 + lane + 32 * b;
        unsigned int keep = __ballot_sync(full, j <= N_BITS && saw_cost(x, d, g, j) <= hi);
        if (lane == b) row = keep;
    }
#endif
    #pragma unroll 1
    for (int b = LAGS_PER_LANE - 1; b >= 0; --b) {
        int lag = lane + 32 * b;
        int z = (lag > 0 && lag < N_BITS) ? (int)c[lag] : 0;
        unsigned int mask = __ballot_sync(full, z > target || z < -target);
        while (mask) {
            int src = 31 - __clz(mask);
            mask ^= 1u << src;
            int k = src + 32 * b;
            int v = __shfl_sync(full, z, src);
            int m = ((v < 0 ? -v : v) - target + 1) >> 1;
            int u = 2 * k < N_BITS ? 2 : 1;
            if (m > 2 * u) return false;
            if (lane == count) saved = k | (m << 10) | ((v < 0) << 14);
            ++count;
            row &= saw_site_mask(lane, signs, k, v, m - u);
            if (__reduce_add_sync(full, __popc(row)) < 2) return false;
        }
    }
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        unsigned int r = __shfl_sync(full, row, b);
        live |= ((r >> lane) & 1u) << b;
    }
    return __popc(__ballot_sync(full, live != 0)) >= 2;
}
#endif

#if MASK_SINGLE == 2
__device__ __noinline__ void saw_double_catch(
#else
__device__ __forceinline__ void saw_double_catch(
#endif
    int lane, const signed char* x, const short* c, const short* d, const short* g,
    int target, int lo, int hi, signed char* best, int& best_psl, int& best_v,
    long long& best_energy
) {
    const unsigned int full = 0xffffffffu;
    unsigned int live = 0;
    int saved = 0, count = 0;
#if SAW_MASK_PAIR > 0
    if (!saw_pair_candidates(lane, x, c, d, g, target, hi, live, saved, count)) return;
#else
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        int p = 1 + lane + 32 * b;
        if (p <= N_BITS && saw_cost(x, d, g, p) <= hi) live |= 1u << b;
    }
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
#endif
    int p = 0, delta = 0x3fffffff;
    while (live) {
        int j = 1 + lane + 32 * (__ffs(live) - 1);
        live &= live - 1;
        int cost = saw_cost(x, d, g, j);
#if SAW_MASK_PAIR == 2
        if (cost < delta && cost <= hi) { p = j; delta = cost; }
#else
        if (cost < delta) { p = j; delta = cost; }
#endif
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
            best_psl = __reduce_max_sync(full, peak);
            best_energy = (long long)__reduce_add_sync(full, energy);
            best_v = 0;
            for (int t = lane + 1; t <= N_BITS; t += 32) {
                best[t - 1] = (signed char)((t == i || t == j) ? -x[t] : x[t]);
            }
            __syncwarp();
            return;
        }
    }
}
#endif

#if MASK_SINGLE > 0
// bit-parallel funnel-shift single-flip witness scan
#if MASK_SINGLE == 2
__device__ __noinline__ void saw_mask_single(
#else
__device__ __forceinline__ void saw_mask_single(
#endif
    int lane, const signed char* x, const short* c, const short* d, const short* g,
    int cap, int current_e, signed char* best, int& best_psl, int& best_v, long long& best_e
) {
    const unsigned int full = 0xffffffffu;
    unsigned int word = saw_sign_word(lane, x);
    unsigned int live = saw_valid_word(lane);
    int count = N_BITS;
    #pragma unroll 1
    for (int pass = 0; pass < 2 && count > 2; ++pass) {
        #pragma unroll 1
        for (int block = LAGS_PER_LANE - 1; block >= 0 && count > 2; --block) {
            int j = lane + 32 * block;
            int val = (j > 0 && j < N_BITS) ? (int)c[j] : 0;
            int size = val < 0 ? -val : val;
            int test = pass == 0 ? size > cap : j > 0 && j < N_BITS && size <= cap && size > cap - 4;
            unsigned int active = __ballot_sync(full, test);
            while (active && count > 2) {
                int src = 31 - __clz(active);
                active ^= 1u << src;
                int k = 32 * block + src;
                int ck = __shfl_sync(full, val, src);
                int excess = (ck < 0 ? -ck : ck) - cap;
                if (excess > 4) return;
                int need = excess > 2 ? 2 : excess > 0 ? 1 : excess > -2 ? 0 : -1;
                live &= saw_site_mask(lane, word, k, ck, need);
                count = __reduce_add_sync(full, __popc(live));
                if (!count) return;
            }
        }
    }
    for (;;) {
        unsigned int nonempty = __ballot_sync(full, live != 0);
        if (!nonempty) return;
        int src = __ffs(nonempty) - 1;
        int j = 32 * src + __shfl_sync(full, __ffs(live) - 1, src);
        if (lane == src) live &= live - 1;
        int p = j + 1;
        int sign = (int)x[p], peak = 0, high = 0;
        #pragma unroll
        for (int block = 0; block < LAGS_PER_LANE; ++block) {
            int k = lane + 32 * block;
            if (k > 0 && k < N_BITS) {
                int l = p > k ? (int)x[p - k] : 0;
                int r = p + k <= N_BITS ? (int)x[p + k] : 0;
                int z = (int)c[k] - 2 * sign * (l + r);
                int a = z < 0 ? -z : z;
                peak = peak > a ? peak : a;
                high += a == cap;
            }
        }
        int w = __reduce_max_sync(full, peak);
        if (w <= cap) {
            int v = 2 * __reduce_add_sync(full, high);
            int e = current_e + 4 * (2 * N_BITS - 2 + (int)d[2 * p] - sign * (int)g[p]);
            if (w < best_psl || (w == best_psl && (v < best_v || (v == best_v && e < best_e)))) {
                best_psl = w; best_v = v; best_e = (long long)e;
                for (int i = lane; i < N_BITS; i += 32) best[i] = (signed char)(i == j ? -x[i + 1] : x[i + 1]);
                __syncwarp();
            }
        }
    }
}
#endif

#if SAW_PRESSURE > 0
// exact bit-parallel V_after - V_before for all 8 shortlist slots
__device__ __forceinline__ unsigned int saw_prefix_bits(int size) {
    return size <= 0 ? 0u : size >= 32 ? 0xffffffffu : (1u << size) - 1u;
}

__device__ __forceinline__ int saw_slot_excess(
    int lane, int site, const signed char* x, const short* c, int target
) {
    const unsigned int full = 0xffffffffu;
#if FAST_PLANES
    const unsigned int word = saw_sign_word(lane, x);
    int i = __shfl_sync(full, site, lane & 7);
    if (i < 0) i = 0;
    unsigned int mid = x[i + 1] > 0 ? full : 0;
    int answer = 0;
    #pragma unroll
    for (int base = 0; base < LAGS_PER_LANE; base += 4) {
        unsigned int neg = 0, qm = 0, q0 = 0, q1 = 0, q2 = 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (base + r < LAGS_PER_LANE) {
                int k = lane + 32 * (base + r);
                int ck = (k > 0 && k < N_BITS) ? (int)c[k] : 0;
                int a = ck < 0 ? -ck : ck;
                unsigned int sg = __ballot_sync(full, ck < 0);
                unsigned int mm = __ballot_sync(full, a > target - 4);
                unsigned int zz = __ballot_sync(full, a > target - 2);
                unsigned int uu = __ballot_sync(full, a > target);
                unsigned int vv = __ballot_sync(full, a > target + 2);
                if ((lane >> 3) == r) { neg = sg; qm = mm; q0 = zz; q1 = uu; q2 = vv; }
            }
        }
        int b = base + (lane >> 3);
        int f = (i >> 5) + b, r = (i >> 5) - b;
        unsigned int f0 = __shfl_sync(full, word, f & 31);
        unsigned int f1 = __shfl_sync(full, word, (f + 1) & 31);
        unsigned int r0 = __shfl_sync(full, word, r & 31);
        unsigned int r1 = __shfl_sync(full, word, (r - 1) & 31);
        unsigned int plus = __funnelshift_r(f0, f1, i & 31);
        unsigned int minus = __brev(__funnelshift_l(r1, r0, 31 - (i & 31)));
        unsigned int a = saw_prefix_bits(N_BITS - i - 32 * b);
        unsigned int d = saw_prefix_bits(i + 1 - 32 * b);
        unsigned int goal = mid ^ neg;
        unsigned int left = (minus ^ goal) & d, right = (plus ^ goal) & a;
        unsigned int good = ~(left | right);
        unsigned int both_bad = left & right;
        answer += __popc((both_bad | ((left | right) & (a ^ d))) & q0);
        answer += __popc(both_bad & qm);
        answer -= __popc(good & (a | d) & q1);
        answer -= __popc(good & a & d & q2);
    }
    answer += __shfl_sync(full, answer, lane ^ 8);
    answer += __shfl_sync(full, answer, lane ^ 16);
    return 2 * answer;
#else
    unsigned int word = 0, neg = 0, qm = 0, q0 = 0, q1 = 0, q2 = 0;
    #pragma unroll
    for (int b = 0; b < LAGS_PER_LANE; ++b) {
        int k = lane + 32 * b;
        int ck = (k > 0 && k < N_BITS) ? (int)c[k] : 0;
        int a = ck < 0 ? -ck : ck;
        unsigned int xx = __ballot_sync(full, k < N_BITS && x[k + 1] > 0);
        unsigned int sg = __ballot_sync(full, ck < 0);
        unsigned int m = __ballot_sync(full, a > target - 4);
        unsigned int z = __ballot_sync(full, a > target - 2);
        unsigned int u = __ballot_sync(full, a > target);
        unsigned int v = __ballot_sync(full, a > target + 2);
        if (lane == b) { word = xx; neg = sg; qm = m; q0 = z; q1 = u; q2 = v; }
    }
    int i = __shfl_sync(full, site, lane & 7);
    if (i < 0) i = 0;
    unsigned int mid = x[i + 1] > 0 ? full : 0;
    int answer = 0;
    #pragma unroll
    for (int base = 0; base < LAGS_PER_LANE; base += 4) {
        int b = base + (lane >> 3);
        int f = (i >> 5) + b, r = (i >> 5) - b;
        unsigned int f0 = __shfl_sync(full, word, f & 31);
        unsigned int f1 = __shfl_sync(full, word, (f + 1) & 31);
        unsigned int r0 = __shfl_sync(full, word, r & 31);
        unsigned int r1 = __shfl_sync(full, word, (r - 1) & 31);
        unsigned int plus = __funnelshift_r(f0, f1, i & 31);
        unsigned int minus = __brev(__funnelshift_l(r1, r0, 31 - (i & 31)));
        unsigned int a = saw_prefix_bits(N_BITS - i - 32 * b);
        unsigned int d = saw_prefix_bits(i + 1 - 32 * b);
        unsigned int goal = mid ^ __shfl_sync(full, neg, b);
        unsigned int left = (minus ^ goal) & d, right = (plus ^ goal) & a;
        unsigned int none = ~(left | right);
        unsigned int down_one = none & (a | d), down_two = none & a & d;
        unsigned int up_two = left & right;
        unsigned int up_one = up_two | ((left | right) & (a ^ d));
        answer += __popc(up_one & __shfl_sync(full, q0, b));
        answer += __popc(up_two & __shfl_sync(full, qm, b));
        answer -= __popc(down_one & __shfl_sync(full, q1, b));
        answer -= __popc(down_two & __shfl_sync(full, q2, b));
    }
    answer += __shfl_sync(full, answer, lane ^ 8);
    answer += __shfl_sync(full, answer, lane ^ 16);
    return 2 * answer;
#endif
}
#endif

struct V19Result {
    int best_psl;
    int best_vmass;
    int shifts_taken;
    int look_overrides;
    long long best_energy;
    unsigned long long evals;
};

// arm_id:
//   0: V19 Lookahead (band=320, 75% future: 4*Ri + 3*(Rj + Iij/4)) + 4 Shifts
//   1: V19 Lookahead (band=250, 50% future: 2*Ri + 1*(Rj + Iij/4)) + 4 Shifts
//   2: V19 Lookahead (band=320, 75%, only when dE >= -160) + 4 Shifts
//   3: V18.4 Pure-L2 Control (Interleaved Bloom, No Lookahead) + 4 Shifts
#if MASK_SINGLE == 2
extern "C" __global__ void __launch_bounds__(32 * WARPS_PER_BLOCK, 4) blackwell_v19_kernel(
#else
extern "C" __global__ void blackwell_v19_kernel(
#endif
    signed char* __restrict__ cur_seqs,
    signed char* __restrict__ best_seqs,
    const int* __restrict__ arm_ids,
    V19Result* __restrict__ out_res,
    int n_walkers,
    int target_psl,
    int steps_per_round,
    unsigned long long round_seed
) {
    int warp_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wid = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
#if HASH_SHARED
    __shared__ unsigned long long ztab[N_BITS];
    for (int j = threadIdx.x; j < N_BITS; j += blockDim.x) ztab[j] = zobrist_bit(j);
    __syncthreads();
#endif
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
    int arm = arm_ids[wid];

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
        if (X[j + 1] > 0) cur_hash ^= ZBIT(j);
    }
    cur_hash = warp_reduce_xor_u64(cur_hash);
    int cur_bank = 0;
    int roll_cnt = 0;
    if (lane == 0) bloom_insert(bloom, cur_bank, cur_hash);
    __syncwarp();

    unsigned long long rng = round_seed ^ ((unsigned long long)(wid + 1) * 0x9E3779B97F4A7C15ULL);
    xorshift64(rng);
    xorshift64(rng);

    int my_steps = (steps_per_round * N_BITS) / (N_BITS + 4);
    int shifts_taken = 0;
    int look_overrides = 0;
    int last_flip = -1;
#if REUSE_DOWNHILL
    int planned_j = -1;
#endif
    int near_cap = target_psl + 1;
    int half_k = (N_BITS + 1) >> 1;
    unsigned long long evals = 0ULL;

    // Precompute unordered pair (u < v) for lanes 0..27 once per thread
    int pair_u = lane & 7;
    int pair_v = (pair_u + 1 + (lane >> 3)) & 7;
    if (pair_u > pair_v) { int tmp = pair_u; pair_u = pair_v; pair_v = tmp; }

    for (int step = 0; step < my_steps; step++) {
        unsigned long long rv = xorshift64(rng);
        int start = (int)(rv % (unsigned long long)N_BITS);

        // 1. Scan C[1..N-1] for cur_max_c, half-lag skip, and optional V19.7 exact 2-flip violation sum
        int l_maxc = 0, l_half_bad = 0;
#if SAW_PAIR_V > 0
        int l_catch_excess = 0;
#endif
        #pragma unroll
        for (int m = 0; m < LAGS_PER_LANE; m++) {
            int k = lane + (m << 5);
            if (k > 0 && k < N_BITS) {
                int a = (int)C[k]; if (a < 0) a = -a;
                if (a > l_maxc) l_maxc = a;
                if (k >= half_k && a > near_cap + 2) l_half_bad = 1;
#if SAW_PAIR_V > 0
                if (a > T_lim[m]) l_catch_excess += (a - T_lim[m]);
#endif
            }
        }
        int cur_max_c = warp_reduce_max(l_maxc);
        int skip_flip_catch = (cur_max_c > near_cap + 4) || (__any_sync(0xFFFFFFFFu, l_half_bad) != 0);
#if SAW_PAIR_V > 0
        int v_now = warp_reduce_sum_i32(l_catch_excess);
#endif

        // 2. Exact all-neighbor flip catch (independent of Bloom & lookahead)
        if (!skip_flip_catch) {
#if MASK_SINGLE > 0
            saw_mask_single(lane, X, C, Dp, Gp, near_cap, cur_Ep, bestS, best_psl, best_vmass, best_energy);
#else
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
#endif
        }

#if SAW_PAIR_V > 0
        // 2b. V19.7 zero-spill 32-lane two-flip side catch
        if (best_psl > target_psl && cur_max_c <= target_psl + 8 && v_now <= SAW_PAIR_V) {
            saw_double_catch(lane, X, C, Dp, Gp, target_psl, SAW_PAIR_LO, SAW_PAIR_HI,
                             bestS, best_psl, best_vmass, best_energy);
        }
#endif

        // 3. O(N) Algebraic Ranking of all N flips + Lazy Interleaved Bloom Probe
        int best_move_type = 0; // 0=flip, 1=left, 2=right
        int best_move_param = -1;
        int best_move_Ep = 0x3FFFFFFF;
        unsigned long long best_move_hash = cur_hash;
        int used_plan = 0;

#if REUSE_DOWNHILL
        if (planned_j >= 0 && cur_max_c > near_cap + 2) {
            unsigned long long ph = cur_hash ^ ZBIT(planned_j);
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
#endif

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
            unsigned int wk = __reduce_min_sync(0xFFFFFFFFu, local_min);
            if (wk == 0xFFFFFFFFu) break;
            int wrot = (int)(wk & 511u);
            int wj = start + wrot;
            if (wj >= N_BITS) wj -= N_BITS;
            unsigned long long nh = cur_hash ^ ZBIT(wj);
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

        // 4. Evaluate all 4 End-Shifts (O(1) when cur_max_c > near_cap + 2)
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
#if HASH_SHARED
                unsigned long long sh = (sdir == 0) ? hash_left_shift(ztab, X, lane, sz) : hash_right_shift(ztab, X, lane, sz);
#else
                unsigned long long sh = (sdir == 0) ? hash_left_shift(X, lane, sz) : hash_right_shift(X, lane, sz);
#endif
                if (!bloom_contains(bloom, sh)) {
                    best_move_type = 1 + sdir;
                    best_move_param = sz;
                    best_move_Ep = sep[sc];
                    best_move_hash = sh;
                }
            }
        }

        // 5. V19 EXACT O(1) 2-FLIP LOOKAHEAD (28-Lane Parallel, ONLY on a flip win)
        //    Extract lowest 8 lane minima within band; evaluate all 28 unordered pairs in 1 warp step
        if (arm <= 2 && best_move_type == 0 && best_move_param >= 0) {
            int dE0 = best_move_Ep - cur_Ep;
            int do_look = (arm != 2) || (dE0 >= -160);
            if (do_look) {
                int band = (arm == 1) ? 250 : 320;
                int e_cap = best_move_Ep + band;

#if FAST_SLOTS
                // Branchless exact shortlist extraction
                unsigned int cand_min = (local_min == win_flip_key) ? 0xFFFFFFFFu : local_min;
                unsigned int my_slot_key = (lane == 0) ? win_flip_key : 0xFFFFFFFFu;
                unsigned int members = __ballot_sync(0xFFFFFFFFu, local_min != 0xFFFFFFFFu && (int)(local_min >> 9) <= e_cap);
                int n_mem = __popc(members);
                int n_slots = n_mem > 8 ? 8 : n_mem;
                #pragma unroll
                for (int r = 1; r < 8; r++) {
                    unsigned int mk = __reduce_min_sync(0xFFFFFFFFu, cand_min);
                    if (lane == r) my_slot_key = mk;
                    if (cand_min == mk) cand_min = 0xFFFFFFFFu;
                }
                if (lane >= n_slots) my_slot_key = 0xFFFFFFFFu;
#else
                // Remove slot 0 (already accepted win_flip_key) from lane's local_min
                unsigned int cand_min = (local_min == win_flip_key) ? 0xFFFFFFFFu : local_min;
                // Lane r holds slot_key for shortlist rank r (0..7)
                unsigned int my_slot_key = (lane == 0) ? win_flip_key : 0xFFFFFFFFu;
                int n_slots = 1;

                #pragma unroll
                for (int r = 1; r < 8; r++) {
                    unsigned int mk = __reduce_min_sync(0xFFFFFFFFu, cand_min);
                    if (mk == 0xFFFFFFFFu || (int)(mk >> 9) > e_cap) break;
                    if (lane == r) my_slot_key = mk;
                    if (cand_min == mk) cand_min = 0xFFFFFFFFu;
                    n_slots = r + 1;
                }
#endif

                if (n_slots >= 3) {
                    // Decode each lane's slot key (lanes 0..7) & check single-flip Bloom in parallel
                    int my_sj = -1;
                    int my_sEp = 0;
                    int my_s_ok = 0;
#if HASH_SHUFFLE
                    unsigned long long my_z = 0ULL;
#endif
                    if (lane < n_slots && my_slot_key != 0xFFFFFFFFu) {
                        int srot = (int)(my_slot_key & 511u);
                        int sj = start + srot;
                        if (sj >= N_BITS) sj -= N_BITS;
                        my_sj = sj;
                        my_sEp = (int)(my_slot_key >> 9);
#if HASH_SHUFFLE
                        my_z = (lane == 0) ? (cur_hash ^ best_move_hash) : ZBIT(sj);
                        my_s_ok = (lane == 0) || !bloom_contains(bloom, cur_hash ^ my_z);
#else
                        my_s_ok = (lane == 0) ? 1 : (!bloom_contains(bloom, cur_hash ^ ZBIT(sj)));
#endif
                    }
                    unsigned int adm_mask = __ballot_sync(0xFFFFFFFFu, my_s_ok != 0);

                    // Shuffle u and v slot endpoints across all 32 lanes (all 32 lanes participate)
                    int ju  = __shfl_sync(0xFFFFFFFFu, my_sj, pair_u);
                    int jv  = __shfl_sync(0xFFFFFFFFu, my_sj, pair_v);
                    int Epu = __shfl_sync(0xFFFFFFFFu, my_sEp, pair_u);
                    int Epv = __shfl_sync(0xFFFFFFFFu, my_sEp, pair_v);
#if HASH_SHUFFLE
                    unsigned long long zu = __shfl_sync(0xFFFFFFFFu, my_z, pair_u);
                    unsigned long long zv = __shfl_sync(0xFFFFFFFFu, my_z, pair_v);
#endif
#if SAW_PRESSURE > 0
                    int excess_u = 0, excess_v = 0;
#if SAW_PRESSURE_GATE > 0
                    if (v_now <= SAW_PRESSURE_GATE) {
                        int my_excess = saw_slot_excess(lane, my_sj, X, C, target_psl);
                        excess_u = __shfl_sync(0xFFFFFFFFu, my_excess, pair_u);
                        excess_v = __shfl_sync(0xFFFFFFFFu, my_excess, pair_v);
                    }
#else
                    {
                        int my_excess = saw_slot_excess(lane, my_sj, X, C, target_psl);
                        excess_u = __shfl_sync(0xFFFFFFFFu, my_excess, pair_u);
                        excess_v = __shfl_sync(0xFFFFFFFFu, my_excess, pair_v);
                    }
#endif
#endif

                    unsigned int pair_score_key = 0xFFFFFFFFu;
                    int chosen_slot = -1;
                    int chosen_j = -1;
                    int chosen_Ep = 0;
#if REUSE_DOWNHILL
                    int chosen_j2 = -1;
                    int chosen_d2 = 1;
#endif

                    if (lane < 28 && pair_v < n_slots && ju >= 0 && jv >= 0) {
                        int u_ok = (int)((adm_mask >> pair_u) & 1u);
                        int v_ok = (int)((adm_mask >> pair_v) & 1u);
                        if (u_ok || v_ok) {
#if HASH_SHUFFLE
                            unsigned long long h_pair = cur_hash ^ zu ^ zv;
#else
                            unsigned long long h_pair = cur_hash ^ ZBIT(ju) ^ ZBIT(jv);
#endif
                            if (!bloom_contains(bloom, h_pair)) {
                                int pi = ju + 1, pj = jv + 1;
                                int xi = (int)X[pi], xj = (int)X[pj];
                                int d = pi - pj; if (d < 0) d = -d;
                                int idx_a = 2 * pj - pi;
                                int idx_b = 2 * pi - pj;
                                int x_2j_i = (idx_a >= 1 && idx_a <= N_BITS) ? (int)X[idx_a] : 0;
                                int x_2i_j = (idx_b >= 1 && idx_b <= N_BITS) ? (int)X[idx_b] : 0;
                                // Exact O(1) quarter-interaction Iij / 4 = 2 xi xj (2C[d]+Dp[pi+pj]) - 4(xi x[2j-i] + xj x[2i-j]) - 8
                                int qI = 2 * xi * xj * (2 * (int)C[d] + (int)Dp[pi + pj])
                                       - 4 * (xi * x_2j_i + xj * x_2i_j) - 8;
                                int Ru = (Epu - cur_Ep) >> 2;
                                int Rv = (Epv - cur_Ep) >> 2;

                                // Pick admissible first move i (with optional V19.9 excess ordering)
                                int take_u = u_ok;
#if SAW_PRESSURE > 0 && SAW_PRESSURE_ORDER > 0
                                if (u_ok && v_ok && (Rv - Ru < SAW_PRESSURE_ORDER * (excess_u - excess_v))) take_u = 0;
#endif
                                int R1, R2;
                                if (take_u) {
                                    chosen_slot = pair_u; chosen_j = ju; chosen_Ep = Epu;
                                    R1 = Ru; R2 = Rv;
#if REUSE_DOWNHILL
                                    chosen_j2 = jv;
#endif
                                } else {
                                    chosen_slot = pair_v; chosen_j = jv; chosen_Ep = Epv;
                                    R1 = Rv; R2 = Ru;
#if REUSE_DOWNHILL
                                    chosen_j2 = ju;
#endif
                                }
#if REUSE_DOWNHILL
                                chosen_d2 = R2 + qI;
#endif
                                // arm==1: 50% future (2*R1 + 1*(R2 + qI)); arm==0/2: 75% future (4*R1 + 3*(R2 + qI))
                                int sc_val = (arm == 1) ? (2 * R1 + (R2 + qI)) : (4 * R1 + 3 * (R2 + qI));
#if SAW_PRESSURE > 0
                                sc_val += SAW_PRESSURE * (take_u ? excess_u : excess_v);
#endif
                                // Bias into positive 23-bit range, tie-break by lower chosen_slot (0..7) & lane (0..27)
                                unsigned int biased = (unsigned int)(sc_val + 4194304);
                                pair_score_key = (biased << 8) | ((unsigned int)chosen_slot << 5) | (unsigned int)lane;
                            }
                        }
                    }

                    unsigned int best_pk = __reduce_min_sync(0xFFFFFFFFu, pair_score_key);
                    if (best_pk != 0xFFFFFFFFu) {
                        int win_lane = (int)(best_pk & 31u);
                        int new_j  = __shfl_sync(0xFFFFFFFFu, chosen_j, win_lane);
                        int new_Ep = __shfl_sync(0xFFFFFFFFu, chosen_Ep, win_lane);
#if REUSE_DOWNHILL
                        int new_j2 = __shfl_sync(0xFFFFFFFFu, chosen_j2, win_lane);
                        int new_d2 = __shfl_sync(0xFFFFFFFFu, chosen_d2, win_lane);
                        if (new_d2 <= 0) planned_j = new_j2;
#endif
                        if (new_j != best_move_param) look_overrides++;
                        best_move_param = new_j;
                        best_move_Ep = new_Ep;
#if HASH_SHUFFLE
                        best_move_hash = cur_hash ^ __shfl_sync(0xFFFFFFFFu, my_z, (best_pk >> 5) & 7u);
#else
                        best_move_hash = cur_hash ^ ZBIT(new_j);
#endif
                    }
                }
            }
        }
        } // end if (!used_plan)

        evals += used_plan ? 1ULL : (unsigned long long)(N_BITS + 4);

        // 6. Apply winning single move in O(N)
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
#if !FIFO_TAGS
        roll_cnt++;
        if (roll_cnt >= ROLL_EPOCH) {
            cur_bank ^= 1;
            unsigned int clear_mask = ~(0x55555555u << cur_bank);
            #pragma unroll
            for (int w = 0; w < 8; w++) bloom[lane + (w << 5)] &= clear_mask;
            roll_cnt = 0;
            __syncwarp();
        }
#endif
        if (lane == 0) bloom_insert(bloom, cur_bank, cur_hash);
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
"#;

#[inline]
fn splitmix64_cpu(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn eval_exact_cpu(seq: &[i8], target: i32) -> (i32, i32, i64, i32, f64) {
    let n = seq.len();
    let mut psl = 0i32;
    let mut vmass = 0i32;
    let mut energy = 0i64;
    let mut peaks = 0i32;
    let mut sum_tight = 0.0f64;
    let mut cnt_tight = 0usize;
    let mut sum_loose = 0.0f64;
    let mut cnt_loose = 0usize;
    let k_cut = (n * 81) / 100;
    for k in 1..n {
        let mut c = 0i32;
        for i in 0..(n - k) { c += (seq[i] as i32) * (seq[i + k] as i32); }
        let a = c.abs();
        if a > psl { psl = a; }
        let is_tight = ((target ^ ((n - k) as i32)) & 1) != 0;
        let tlim = target - if is_tight { 1 } else { 0 };
        if a > tlim { vmass += a - tlim; }
        if a > target { peaks += 1; }
        energy += (a as i64) * (a as i64);
        if k <= k_cut {
            if is_tight { sum_tight += (a * a) as f64; cnt_tight += 1; }
            else { sum_loose += (a * a) as f64; cnt_loose += 1; }
        }
    }
    let rms_t = (sum_tight / cnt_tight.max(1) as f64).sqrt();
    let rms_l = (sum_loose / cnt_loose.max(1) as f64).sqrt();
    (psl, vmass, energy, peaks, rms_t / rms_l.max(1e-9))
}

fn seq_to_hex(seq: &[i8]) -> String {
    let n = seq.len();
    let pad = (4 - (n % 4)) % 4;
    let total = n + pad;
    let mut out = String::with_capacity(total / 4);
    for chunk in (0..total).step_by(4) {
        let mut nib = 0u8;
        for b in 0..4 {
            let idx = chunk + b;
            let bit = if idx < pad { 0u8 } else if seq[idx - pad] > 0 { 1u8 } else { 0u8 };
            nib = (nib << 1) | bit;
        }
        out.push(char::from_digit(nib as u32, 16).unwrap());
    }
    out
}

fn canonical_sym_hash(seq: &[i8]) -> u64 {
    let n = seq.len();
    let mut best = [0u64; 8];
    for sym in 0..8 {
        let rev = (sym & 1) != 0;
        let neg = (sym & 2) != 0;
        let alt = (sym & 4) != 0;
        let mut w = [0u64; 8];
        for i in 0..n {
            let j = if rev { n - 1 - i } else { i };
            let mut v = seq[j];
            if neg { v = -v; }
            if alt && (i & 1) == 1 { v = -v; }
            if v > 0 { w[i >> 6] |= 1u64 << (i & 63); }
        }
        if sym == 0 || w < best { best = w; }
    }
    let mut h = 0x9E3779B97F4A7C15u64;
    for &x in &best { h = splitmix64_cpu(h ^ x); }
    h
}

fn init_cuda_and_compile(n: usize, warps_per_block: usize, reuse_downhill: bool, fused_flip: bool, hash_shuffle: bool, hash_shared: bool, fifo_words: usize, dbl_v: i32, dbl_lo: i32, dbl_hi: i32, mask_single: i32, pressure_w: i32, pressure_gate: i32, pair_mask: i32, pressure_order: i32, fast_slots: bool, fast_planes: bool) -> (
    String, i32, *mut c_void, *mut c_void, CuCtxSyncFn, CuMemAllocFn, CuMemFreeFn, CuMemcpyHtoDFn, CuMemcpyDtoHFn, CuLaunchKernelFn
) {
    unsafe {
        let dirs = [
            ".venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.8\\bin",
            "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6\\bin",
            "..\\code_search\\.venv\\Lib\\site-packages\\nvidia\\cuda_nvrtc\\bin",
        ];
        let mut nvrtc_path = String::new();
        for dir in &dirs {
            let p = Path::new(dir).join("nvrtc64_120_0.dll");
            if p.exists() {
                let abs_dir = fs::canonicalize(dir).unwrap();
                let s = abs_dir.to_string_lossy().trim_start_matches("\\\\?\\").to_string();
                SetDllDirectoryA(CString::new(s.as_str()).unwrap().as_ptr());
                nvrtc_path = format!("{}\\nvrtc64_120_0.dll", s);
                break;
            }
        }
        assert!(!nvrtc_path.is_empty(), "nvrtc64_120_0.dll not found!");
        let cuda_dll = LoadLibraryA(CString::new("nvcuda.dll").unwrap().as_ptr());
        let nvrtc_dll = LoadLibraryA(CString::new(nvrtc_path.as_str()).unwrap().as_ptr());
        assert!(!cuda_dll.is_null() && !nvrtc_dll.is_null());

        let cuInit: CuInitFn = load_sym(cuda_dll, "cuInit");
        let cuDeviceGet: CuDeviceGetFn = load_sym(cuda_dll, "cuDeviceGet");
        let cuDeviceGetName: CuDeviceGetNameFn = load_sym(cuda_dll, "cuDeviceGetName");
        let cuDeviceGetAttr: CuDeviceGetAttrFn = load_sym(cuda_dll, "cuDeviceGetAttribute");
        let cuCtxCreate: CuCtxCreateFn = load_sym(cuda_dll, "cuCtxCreate_v2");
        let cuCtxSync: CuCtxSyncFn = load_sym(cuda_dll, "cuCtxSynchronize");
        let cuModuleLoadData: CuModuleLoadDataFn = load_sym(cuda_dll, "cuModuleLoadData");
        let cuModuleGetFn: CuModuleGetFnFn = load_sym(cuda_dll, "cuModuleGetFunction");
        let cuMemAlloc: CuMemAllocFn = load_sym(cuda_dll, "cuMemAlloc_v2");
        let cuMemFree: CuMemFreeFn = load_sym(cuda_dll, "cuMemFree_v2");
        let cuMemcpyHtoD: CuMemcpyHtoDFn = load_sym(cuda_dll, "cuMemcpyHtoD_v2");
        let cuMemcpyDtoH: CuMemcpyDtoHFn = load_sym(cuda_dll, "cuMemcpyDtoH_v2");
        let cuLaunchKernel: CuLaunchKernelFn = load_sym(cuda_dll, "cuLaunchKernel");

        assert_eq!(cuInit(0), 0);
        let mut dev = 0i32;
        assert_eq!(cuDeviceGet(&mut dev, 0), 0);
        let mut name_buf = [0i8; 256];
        cuDeviceGetName(name_buf.as_mut_ptr(), 256, dev);
        let gpu_name = std::ffi::CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned();
        let mut sm_count = 0i32;
        cuDeviceGetAttr(&mut sm_count, 16, dev);
        let mut ctx: *mut c_void = std::ptr::null_mut();
        assert_eq!(cuCtxCreate(&mut ctx, 0, dev), 0);

        let nvrtcCreateProgram: NvrtcCreateProgFn = load_sym(nvrtc_dll, "nvrtcCreateProgram");
        let nvrtcCompileProgram: NvrtcCompileProgFn = load_sym(nvrtc_dll, "nvrtcCompileProgram");
        let nvrtcGetProgramLogSize: NvrtcGetLogSizeFn = load_sym(nvrtc_dll, "nvrtcGetProgramLogSize");
        let nvrtcGetProgramLog: NvrtcGetLogFn = load_sym(nvrtc_dll, "nvrtcGetProgramLog");
        let nvrtcGetPTXSize: NvrtcGetPtxSizeFn = load_sym(nvrtc_dll, "nvrtcGetPTXSize");
        let nvrtcGetPTX: NvrtcGetPtxFn = load_sym(nvrtc_dll, "nvrtcGetPTX");
        let nvrtcDestroyProgram: NvrtcDestroyProgFn = load_sym(nvrtc_dll, "nvrtcDestroyProgram");

        let src_c = CString::new(CUDA_SRC).unwrap();
        let name_c = CString::new("blackwell_v19.cu").unwrap();
        let mut prog: *mut c_void = std::ptr::null_mut();
        assert_eq!(nvrtcCreateProgram(&mut prog, src_c.as_ptr(), name_c.as_ptr(), 0, std::ptr::null(), std::ptr::null()), 0);

        let opt_arch = CString::new("--gpu-architecture=compute_120").unwrap();
        let opt_n = CString::new(format!("-DN_BITS={}", n)).unwrap();
        let opt_wpb = CString::new(format!("-DWARPS_PER_BLOCK={}", warps_per_block)).unwrap();
        let opt_reuse = CString::new(format!("-DREUSE_DOWNHILL={}", if reuse_downhill { 1 } else { 0 })).unwrap();
        let opt_flip = CString::new(format!("-DFUSED_FLIP={}", if fused_flip { 1 } else { 0 })).unwrap();
        let opt_hshuf = CString::new(format!("-DHASH_SHUFFLE={}", if hash_shuffle { 1 } else { 0 })).unwrap();
        let opt_hshr = CString::new(format!("-DHASH_SHARED={}", if hash_shared { 1 } else { 0 })).unwrap();
        let opt_fifo = CString::new(format!("-DFIFO_TAGS={}", if fifo_words > 0 { 1 } else { 0 })).unwrap();
        let opt_bw = CString::new(format!("-DBLOOM_WORDS={}", if fifo_words > 0 { fifo_words } else { 256 })).unwrap();
        let opt_dv = CString::new(format!("-DSAW_PAIR_V={}", dbl_v)).unwrap();
        let opt_dlo = CString::new(format!("-DSAW_PAIR_LO={}", dbl_lo)).unwrap();
        let opt_dhi = CString::new(format!("-DSAW_PAIR_HI={}", dbl_hi)).unwrap();
        let opt_msk = CString::new(format!("-DMASK_SINGLE={}", mask_single)).unwrap();
        let opt_prs = CString::new(format!("-DSAW_PRESSURE={}", pressure_w)).unwrap();
        let opt_prsg = CString::new(format!("-DSAW_PRESSURE_GATE={}", pressure_gate)).unwrap();
        let opt_pmsk = CString::new(format!("-DSAW_MASK_PAIR={}", pair_mask)).unwrap();
        let opt_pord = CString::new(format!("-DSAW_PRESSURE_ORDER={}", pressure_order)).unwrap();
        let opt_fsl = CString::new(format!("-DFAST_SLOTS={}", if fast_slots { 1 } else { 0 })).unwrap();
        let opt_fpl = CString::new(format!("-DFAST_PLANES={}", if fast_planes { 1 } else { 0 })).unwrap();
        let opts = [opt_arch.as_ptr(), opt_n.as_ptr(), opt_wpb.as_ptr(), opt_reuse.as_ptr(), opt_flip.as_ptr(), opt_hshuf.as_ptr(), opt_hshr.as_ptr(), opt_fifo.as_ptr(), opt_bw.as_ptr(), opt_dv.as_ptr(), opt_dlo.as_ptr(), opt_dhi.as_ptr(), opt_msk.as_ptr(), opt_prs.as_ptr(), opt_prsg.as_ptr(), opt_pmsk.as_ptr(), opt_pord.as_ptr(), opt_fsl.as_ptr(), opt_fpl.as_ptr()];
        let comp = nvrtcCompileProgram(prog, opts.len() as i32, opts.as_ptr());
        if comp != 0 {
            let mut log_sz = 0usize;
            nvrtcGetProgramLogSize(prog, &mut log_sz);
            let mut log_buf = vec![0u8; log_sz];
            nvrtcGetProgramLog(prog, log_buf.as_mut_ptr() as *mut c_char);
            panic!("NVRTC compile failed ({}):\n{}", comp, String::from_utf8_lossy(&log_buf));
        }

        let mut ptx_sz = 0usize;
        nvrtcGetPTXSize(prog, &mut ptx_sz);
        let mut ptx = vec![0u8; ptx_sz];
        nvrtcGetPTX(prog, ptx.as_mut_ptr() as *mut c_char);
        nvrtcDestroyProgram(&mut prog);

        let mut module: *mut c_void = std::ptr::null_mut();
        assert_eq!(cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void), 0);
        let mut kfn: *mut c_void = std::ptr::null_mut();
        assert_eq!(cuModuleGetFn(&mut kfn, module, CString::new("blackwell_v19_kernel").unwrap().as_ptr()), 0);

        (gpu_name, sm_count, ctx, kfn, cuCtxSync, cuMemAlloc, cuMemFree, cuMemcpyHtoD, cuMemcpyDtoH, cuLaunchKernel)
    }
}

#[derive(Default, Clone)]
struct ArmStats {
    evals: u64,
    bursts: u64,
    shifts: u64,
    overrides: u64,
    hits_rec: u64,
    near_all: u64,
    near_le10: u64,
    near_le7: u64,
    near_le5: u64,
    near_le3: u64,
    near_le1: u64,
    min_peaks: i32,
    sum_peaks: i64,
    sum_f: f64,
}

impl ArmStats {
    fn new() -> Self { Self { min_peaks: 999, ..Default::default() } }
    fn record_near(&mut self, peaks: i32, f: f64) {
        self.near_all += 1;
        if peaks <= 10 { self.near_le10 += 1; }
        if peaks <= 7 { self.near_le7 += 1; }
        if peaks <= 5 { self.near_le5 += 1; }
        if peaks <= 3 { self.near_le3 += 1; }
        if peaks <= 1 { self.near_le1 += 1; }
        if peaks < self.min_peaks { self.min_peaks = peaks; }
        self.sum_peaks += peaks as i64;
        self.sum_f += f;
    }
}

const ARM_NAMES: [&str; 4] = [
    "A0:V19-L320/75%",
    "A1:V19-L250/50%",
    "A2:V19-L320/Cut",
    "A3:V184-PureCtrl",
];

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut n: usize = 238;
    let mut target: i32 = 9;
    let mut seconds: f64 = 10800.0;
    let mut steps_per_round: i32 = 6400;
    let mut tag = String::from("v19_look");
    let mut blocks_per_sm: usize = 6;
    let mut warps_per_block: usize = 4;
    let mut stop_on_record = false;
    let mut reuse_downhill = false;
    let mut fused_flip = false;
    let mut hash_mode = String::from("base");
    let mut fifo_words: usize = 0;
    let mut dbl_v: i32 = 0;
    let mut dbl_lo: i32 = 360;
    let mut dbl_hi: i32 = 528;
    let mut mask_single: i32 = 0;
    let mut pressure_w: i32 = 0;
    let mut pressure_gate: i32 = 0;
    let mut pair_mask: i32 = 0;
    let mut pressure_order: i32 = 0;
    let mut fast_slots = false;
    let mut fast_planes = false;
    let mut max_rounds: u64 = u64::MAX;
    let mut mode = String::from("ab"); // "ab" (4 arms), "look75" (100% A0), "ctrl" (100% A3)
    let mut fixed_seed: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--n" => { n = args[i + 1].parse().unwrap(); i += 2; }
            "--target" => { target = args[i + 1].parse().unwrap(); i += 2; }
            "--seconds" => { seconds = args[i + 1].parse().unwrap(); i += 2; }
            "--rounds" => { max_rounds = args[i + 1].parse().unwrap(); i += 2; }
            "--steps" => { steps_per_round = args[i + 1].parse().unwrap(); i += 2; }
            "--tag" => { tag = args[i + 1].clone(); i += 2; }
            "--bpsm" => { blocks_per_sm = args[i + 1].parse().unwrap(); i += 2; }
            "--wpb" => { warps_per_block = args[i + 1].parse().unwrap(); i += 2; }
            "--stop-on-record" => { stop_on_record = true; i += 1; }
            "--reuse-downhill" => { reuse_downhill = true; i += 1; }
            "--fused-flip" => { fused_flip = true; i += 1; }
            "--hash-mode" => { hash_mode = args[i + 1].clone(); i += 2; }
            "--fifo-words" => { fifo_words = args[i + 1].parse().unwrap(); i += 2; }
            "--dbl-v" => { dbl_v = args[i + 1].parse().unwrap(); i += 2; }
            "--dbl-lo" => { dbl_lo = args[i + 1].parse().unwrap(); i += 2; }
            "--dbl-hi" => { dbl_hi = args[i + 1].parse().unwrap(); i += 2; }
            "--mask-single" => { mask_single = args[i + 1].parse().unwrap(); i += 2; }
            "--pressure-w" => { pressure_w = args[i + 1].parse().unwrap(); i += 2; }
            "--pressure-gate" => { pressure_gate = args[i + 1].parse().unwrap(); i += 2; }
            "--pair-mask" => { pair_mask = args[i + 1].parse().unwrap(); i += 2; }
            "--pressure-order" => { pressure_order = args[i + 1].parse().unwrap(); i += 2; }
            "--fast-slots" => { fast_slots = true; i += 1; }
            "--fast-planes" => { fast_planes = true; i += 1; }
            "--mode" => { mode = args[i + 1].clone(); i += 2; }
            "--seed" => { fixed_seed = Some(args[i + 1].parse().unwrap()); i += 2; }
            _ => { i += 1; }
        }
    }

    let hash_shuffle = hash_mode == "shuffle" || hash_mode == "both";
    let hash_shared = hash_mode == "shared" || hash_mode == "both";
    let (gpu_name, sm_count, _ctx, kfn, cuCtxSync, cuMemAlloc, cuMemFree, cuMemcpyHtoD, cuMemcpyDtoH, cuLaunchKernel) =
        init_cuda_and_compile(n, warps_per_block, reuse_downhill, fused_flip, hash_shuffle, hash_shared, fifo_words, dbl_v, dbl_lo, dbl_hi, mask_single, pressure_w, pressure_gate, pair_mask, pressure_order, fast_slots, fast_planes);

    let n_blocks = (sm_count as usize) * blocks_per_sm;
    let n_walkers = n_blocks * warps_per_block;

    println!(
        "[Blackwell V19 2-Flip Lookahead + Interleaved Bloom] GPU: {} (sm_120, {} SMs) | N={} | Target PSL<={} | Walkers={} ({}x{}) | Burst={} | Mode={}",
        gpu_name, sm_count, n, target, n_walkers, blocks_per_sm, warps_per_block, steps_per_round, mode
    );

    let mut rng = fixed_seed.unwrap_or_else(|| {
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64 ^ 0x1919_2F11_900D_C0DEu64
    });
    let mut h_cur = vec![1i8; n_walkers * n];
    let mut h_best = vec![1i8; n_walkers * n];
    let mut h_arm = vec![0i32; n_walkers];
    let mut h_res = vec![V19Result::default(); n_walkers];

    for w in 0..n_walkers {
        h_arm[w] = match mode.as_str() {
            "look75" => 0,
            "look50" => 1,
            "lookcut" => 2,
            "ctrl" => 3,
            _ => (w % 4) as i32,
        };
    }

    let seq_bytes = n_walkers * n;
    let arm_bytes = n_walkers * std::mem::size_of::<i32>();
    let res_bytes = n_walkers * std::mem::size_of::<V19Result>();
    let (mut d_cur, mut d_best, mut d_arm, mut d_res) = (0u64, 0u64, 0u64, 0u64);
    unsafe {
        assert_eq!(cuMemAlloc(&mut d_cur, seq_bytes), 0);
        assert_eq!(cuMemAlloc(&mut d_best, seq_bytes), 0);
        assert_eq!(cuMemAlloc(&mut d_arm, arm_bytes), 0);
        assert_eq!(cuMemAlloc(&mut d_res, res_bytes), 0);
        assert_eq!(cuMemcpyHtoD(d_arm, h_arm.as_ptr() as *const c_void, arm_bytes), 0);
    }

    let _ = fs::create_dir_all("results");
    let _ = fs::create_dir_all("logs");
    let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let log_path = format!("logs/{}_n{}_t{}_{}.jsonl", tag, n, target, ts);
    let rec_path = format!("results/v19_RECORD_HITS_n{}_t{}.txt", n, target);
    let near_path = format!("results/v19_near_n{}_psl{}.txt", n, target + 1);

    let mut log_f = OpenOptions::new().create(true).append(true).open(&log_path).unwrap();
    let mut near_f = OpenOptions::new().create(true).append(true).open(&near_path).unwrap();

    let mut seen_rec: HashSet<u64> = HashSet::new();
    let mut seen_near: HashSet<u64> = HashSet::new();
    let mut arm_stats: [ArmStats; 4] = std::array::from_fn(|_| ArmStats::new());

    let mut global_best_psl = 999i32;
    let mut global_best_v = 999i32;
    let mut global_best_e = i64::MAX;
    let mut global_best_hex = String::new();
    let mut total_evals = 0u64;
    let mut total_rec = 0u64;

    let t0 = Instant::now();
    let mut round = 0u64;
    let mut hit_stop = false;

    while t0.elapsed().as_secs_f64() < seconds && round < max_rounds && !hit_stop {
        round += 1;
        for b in h_cur.iter_mut() {
            rng = splitmix64_cpu(rng);
            *b = if (rng & 1) == 0 { 1 } else { -1 };
        }
        unsafe {
            assert_eq!(cuMemcpyHtoD(d_cur, h_cur.as_ptr() as *const c_void, seq_bytes), 0);
            let mut n_w_arg = n_walkers as i32;
            let mut tgt_arg = target;
            let mut stp_arg = steps_per_round;
            let mut rseed = splitmix64_cpu(rng ^ round.wrapping_mul(0x517CC1B727220A95));
            let mut params: [*mut c_void; 8] = [
                &mut d_cur as *mut u64 as *mut c_void,
                &mut d_best as *mut u64 as *mut c_void,
                &mut d_arm as *mut u64 as *mut c_void,
                &mut d_res as *mut u64 as *mut c_void,
                &mut n_w_arg as *mut i32 as *mut c_void,
                &mut tgt_arg as *mut i32 as *mut c_void,
                &mut stp_arg as *mut i32 as *mut c_void,
                &mut rseed as *mut u64 as *mut c_void,
            ];
            let block_x = (warps_per_block * 32) as u32;
            assert_eq!(cuLaunchKernel(kfn, n_blocks as u32, 1, 1, block_x, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut()), 0);
            assert_eq!(cuCtxSync(), 0);
            assert_eq!(cuMemcpyDtoH(h_res.as_mut_ptr() as *mut c_void, d_res, res_bytes), 0);
            assert_eq!(cuMemcpyDtoH(h_best.as_mut_ptr() as *mut c_void, d_best, seq_bytes), 0);
        }

        if round == 1 {
            for w in 0..n_walkers {
                let seq = &h_best[w * n..(w + 1) * n];
                let (cp, cv, ce, _, _) = eval_exact_cpu(seq, target);
                assert_eq!(
                    (h_res[w].best_psl, h_res[w].best_vmass, h_res[w].best_energy),
                    (cp, cv, ce),
                    "V19 GPU/CPU MISMATCH walker={} arm={} shifts={} ov={}",
                    w, h_arm[w], h_res[w].shifts_taken, h_res[w].look_overrides
                );
            }
            println!("[VERIFY] Passed 100% exact GPU==CPU integer check across all {} walkers (V19 2-Flip Lookahead)!", n_walkers);
        }

        for w in 0..n_walkers {
            let r = h_res[w];
            let arm = h_arm[w] as usize;
            total_evals += r.evals;
            arm_stats[arm].evals += r.evals;
            arm_stats[arm].bursts += 1;
            arm_stats[arm].shifts += r.shifts_taken as u64;
            arm_stats[arm].overrides += r.look_overrides as u64;

            if r.best_psl <= target + 1 {
                let seq = &h_best[w * n..(w + 1) * n];
                let (cp, cv, ce, peaks, _) = eval_exact_cpu(seq, target);
                assert_eq!((r.best_psl, r.best_vmass, r.best_energy), (cp, cv, ce));
                let f_val = (n * n) as f64 / (2.0 * ce as f64);
                let sym_h = canonical_sym_hash(seq);

                if cp < global_best_psl
                    || (cp == global_best_psl && (cv < global_best_v || (cv == global_best_v && ce < global_best_e)))
                {
                    global_best_psl = cp; global_best_v = cv; global_best_e = ce;
                    global_best_hex = seq_to_hex(seq);
                }

                if cp <= target {
                    if seen_rec.insert(sym_h) {
                        total_rec += 1;
                        arm_stats[arm].hits_rec += 1;
                        let hx = seq_to_hex(seq);
                        println!(
                            "\n*** TARGET HIT PSL<={} (EXACT VERIFIED #{}): N={} PSL={} V={} F={:.4} shifts={} ov={} {} hex={} ***\n",
                            target, total_rec, n, cp, cv, f_val, r.shifts_taken, r.look_overrides, ARM_NAMES[arm], hx
                        );
                        let mut rf = OpenOptions::new().create(true).append(true).open(&rec_path).unwrap();
                        let _ = writeln!(rf, "{} N={} PSL={} V_{}={} E={} F={:.4} shifts={} ov={} arm={} tag={}",
                            hx, n, cp, target, cv, ce, f_val, r.shifts_taken, r.look_overrides, arm, tag);
                        let _ = rf.flush();
                        if stop_on_record { hit_stop = true; }
                    }
                } else if cp == target + 1 && seen_near.insert(sym_h) {
                    arm_stats[arm].record_near(peaks, f_val);
                    if peaks <= 6 || seen_near.len() <= 4000 {
                        let hx = seq_to_hex(seq);
                        let _ = writeln!(near_f, "{} pk={} V_{}={} F={:.4} sh={} ov={} arm={} orig=V19",
                            hx, peaks, target, cv, f_val, r.shifts_taken, r.look_overrides, arm);
                    }
                }
            }
        }

        if round == 1 || round % 100 == 0 || hit_stop {
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let rate_b = (total_evals as f64) / dt / 1e9;
            println!(
                "\n[R{:04} | {:7.1}s | {:.2}B ev/s | {:.3}T tot | REC={} | SYM_UNIQ={}] BEST: PSL={} V_{}={} hex={}",
                round, dt, rate_b, (total_evals as f64) / 1e12, total_rec, seen_near.len(),
                global_best_psl, target, global_best_v, global_best_hex
            );
            let mut arm_json = Vec::new();
            for a in 0..4 {
                let s = &arm_stats[a];
                if s.evals == 0 { continue; }
                let t_ev = (s.evals as f64) / 1e12;
                let sh_b = (s.shifts as f64) / s.bursts.max(1) as f64;
                let ov_b = (s.overrides as f64) / s.bursts.max(1) as f64;
                let mean_pk = if s.near_all > 0 { s.sum_peaks as f64 / s.near_all as f64 } else { 0.0 };
                let mean_f = if s.near_all > 0 { s.sum_f / s.near_all as f64 } else { 0.0 };
                println!(
                    "  {} | {:5.3}T | REC={:2} | uniq:{:6} ({:5.0}/T) | <=5pk:{:4} ({:5.0}/T) | <=3pk:{:3} ({:5.1}/T) | <=1:{:2} | sh/b={:5.1} ov/b={:6.1} mPk={:4.1} mF={:.2}",
                    ARM_NAMES[a], t_ev, s.hits_rec,
                    s.near_all, (s.near_all as f64) / t_ev,
                    s.near_le5, (s.near_le5 as f64) / t_ev,
                    s.near_le3, (s.near_le3 as f64) / t_ev,
                    s.near_le1, sh_b, ov_b, mean_pk, mean_f
                );
                arm_json.push(format!(
                    "{{\"arm\":{},\"evals\":{},\"rec\":{},\"uniq\":{},\"le10\":{},\"le7\":{},\"le5\":{},\"le3\":{},\"min_pk\":{}}}",
                    a, s.evals, s.hits_rec, s.near_all, s.near_le10, s.near_le7, s.near_le5, s.near_le3,
                    if s.min_peaks == 999 { -1 } else { s.min_peaks }
                ));
            }
            let _ = writeln!(log_f, "{{\"round\":{},\"t\":{:.2},\"total_evals\":{},\"rec\":{},\"best_psl\":{},\"best_v\":{},\"engine\":\"v19\",\"arms\":[{}]}}",
                round, dt, total_evals, total_rec, global_best_psl, global_best_v, arm_json.join(","));
            let _ = log_f.flush();
            let _ = near_f.flush();
        }
    }

    println!("DONE V19 Lookahead: rounds={} elapsed={:.3}s total_evals={:.3e} world_records={} best_PSL={} best_V_{}={} hex={}",
        round, t0.elapsed().as_secs_f64(), total_evals as f64, total_rec, global_best_psl, target, global_best_v, global_best_hex);
    unsafe { cuMemFree(d_cur); cuMemFree(d_best); cuMemFree(d_arm); cuMemFree(d_res); }
}
