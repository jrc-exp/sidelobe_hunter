#!/usr/bin/env python3
"""Self-contained GPU pilot for low aperiodic peak sidelobes.

On the RTX in Colab, run
  python long_psl_rtx.py --out /content/long_pilot --seconds 900
Long runs use --only 8192, 16384, 32768 or 65536, with --profile four.
Use --profile precise for finer prices and a one-level lower target at
32768 and 65536. The 1024 control keeps the original four-child profile.
Use a fresh directory. Only this file, NumPy and a CUDA-compatible CuPy
are needed. No downloads, checkpoints, or existing hunters are used.
Use --native-check for two exact host verifiers and a scalar check of every first-step price.
--save-peaks K limits output to <=K peak lags at T+1 only. All strict hits qualify.
Use --smoke to run only the device checks. A local --cpu --smoke run is
an emulator check using the same pricing and update helpers through C++.
"""
import argparse
import collections
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

import numpy as np

CUDA = r'''
// Each state is a complete sign word and its signed aperiodic lags.
// One lane evaluates eight adjacent edits. Missing neighbours use digit 1,
// -1 uses 0, and +1 uses 2. Addition never carries into the next digit.
#ifdef CPU_ONLY
#include <algorithm>
#include <vector>
#define FIN static inline
#else
#define FIN __device__ __forceinline__
#endif
using U = unsigned;
using H = unsigned long long;
using S = signed char;
using B = unsigned char;
constexpr int L = N_BITS, G = L / 8, K = 4;
#ifndef PLANES
#define PLANES 1
#endif
static_assert(PLANES==1 || PLANES==2, "bad price width");
#ifndef PREFER
#define PREFER 2
#endif
static_assert(PREFER==2 || PREFER==4,"bad preference");
static_assert(L == 1024 || L == 2048 || L == 4096 || L == 8192 || L == 16384 || L == 32768 || L == 65536, "unexpected length");
#if N_BITS == 65536 || defined(STAGED)
static_assert(L>=32768,"staged expansion assumes compact padding");
using Key = H;
#else
using Key = U;
#endif
constexpr int SHIFT=L==65536 ? 16 : L==32768 ? 15 : (L>=8192 ? 14 : 12);
constexpr int METRIC=L==65536 ? 16 : L==32768 ? 15 : (L==16384 ? 14 : 13);
constexpr U MASK=(1u<<SHIFT)-1, MAX_PRICE=sizeof(Key)==8 ? ~0u-1 : (~0u>>SHIFT)-1;
constexpr int TILES=L>=16384 ? L/2048 : (L==8192 ? 2 : 1), TILE=L/TILES;
constexpr int STRIPS=L>=16384 ? L/8192 : 1, LANES=G/STRIPS;
constexpr bool COMPACT=L>=32768;
constexpr int OFFSET=COMPACT ? 1 : G, STORAGE=COMPACT ? G+2 : 3*G+1;
constexpr int BINS=L==65536 ? 384 : L>=16384 ? 256 : 128, STRIDE=BINS*(L/64);
static_assert(TILE%LANES==0 && LANES<=1024 && STRIPS<=8, "unsupported tile shape");
constexpr U ONE = 0x11111111u;
struct Row { U fifth_k, cost; };

FIN int mag(int x) { return x < 0 ? -x : x; }
FIN H tag(int i) {
    H x = (i + 1ull) * 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

FIN U pack8(const S *x) {
    U code = 0;
    #pragma unroll
    for(int j=0; j<8; ++j) code |= U(x[j]+1) << (4*j);
    return code;
}
FIN U load8(const U *p, int i) {
    // At 32768 use a single guard on each side of the packed word.
    // Only the eight signs starting at i need to overlap the word.
    if constexpr(COMPACT) {
        if(i<=-8 || i>=L) return ONE;
    }
    const U j = U(i+8*OFFSET) >> 3, shift = (i & 7)*4;
#ifdef CPU_ONLY
    return U(((H(p[j+1]) << 32) | p[j]) >> shift);
#else
    return __funnelshift_r(p[j], p[j+1], shift);
#endif
}
FIN Row make_row(int k, int c, const B *table) {
    const B *p = table + ((k-1)/64)*BINS;
    U price[5];
    #pragma unroll
    for(int j=0;j<5;j++) {
        int a = mag(c+4-2*j);
        price[j] = p[a < BINS ? a : BINS-1];
    }
    return {U(k)<<8 | price[4], price[0] | (price[1]<<8) |
            (price[2]<<16) | (price[3]<<24)};
}
FIN bool active(Row r) {return r.cost || (r.fifth_k & 255u);}
FIN U permute(Row r, U idx) {
#ifdef CPU_ONLY
    U word=0;
    for(int j=0;j<4;j++) {
        U b = (idx>>(4*j)) & 15u;
        word |= ((b==4 ? r.fifth_k : r.cost>>(8*b)) & 255u) << (8*j);
    }
    return word;
#else
    return __byte_perm(r.cost,r.fifth_k,idx);
#endif
}

// In each byte, bit 7 is exact failure of the current PSL cap.
// Lower 7 bits are an approximate log-probability price. Accumulate
// even and odd bytes in separate 16-bit lanes, flushing every 512 rows.
FIN void expand8(const U *z, const Row *rows, int count, int i, int shift,
                 U *price_sum, U& failure0, U& failure1) {
    const U neg = ((~z[OFFSET+i/8] >> 1) & ONE) * 15u;
    U total[8]={};
    U bad0=0,bad1=0;
    for(int begin=0;begin<count;begin+=512) {
        U e0=0,o0=0,e1=0,o1=0;
        int end = begin+512 < count ? begin+512 : count;
        #pragma unroll 2
        for(int a=begin;a<end;++a) {
            Row r=rows[a];
            const int k=int(r.fifth_k>>8);
            const U s=load8(z,i-k)+load8(z,i+k);
            const U q=(s & ~neg) | ((4u*ONE-s) & neg);
            const U v=permute(r,q), w=permute(r,q>>16);
            e0 += v&0x007f007fu; o0 += (v>>8)&0x007f007fu;
            e1 += w&0x007f007fu; o1 += (w>>8)&0x007f007fu;
            bad0 |= v; bad1 |= w;
        }
        total[0]+=e0&65535u; total[1]+=o0&65535u;
        total[2]+=e0>>16;    total[3]+=o0>>16;
        total[4]+=e1&65535u; total[5]+=o1&65535u;
        total[6]+=e1>>16;    total[7]+=o1>>16;
    }
    failure0 |= bad0;
    failure1 |= bad1;
    #pragma unroll
    for(int j=0;j<8;j++) price_sum[j]+=total[j]<<shift;
}

FIN U site_price(const S *x, const S *start, int i, int j,
                const U *sum, U bad0, U bad1) {
    if(x[i+j]!=start[i+j])return ~0u;
    const bool fail=((j<4 ? bad0 : bad1)>>(8*(j&3)))&128u;
    const U price=fail ? sum[j]+1 : 0;
    return price>MAX_PRICE ? MAX_PRICE : price;
}
FIN Key make_key(U price, int site) {
    return price==~0u ? ~Key(0) : (Key(price)<<SHIFT)|U(site);
}
FIN void rank8(const S *x, const S *start, int i, Key *keys,
               const U *price_sum, U bad0, U bad1) {
    #pragma unroll
    for(int j=0;j<8;j++)
        keys[j]=make_key(site_price(x,start,i,j,price_sum,bad0,bad1),i+j);
}

// PREFER=2 defers choices 3 and 4 until needed. PREFER=4 ranks
// all four choices together. A hash match is resolved against
// the actual signs, so a collision never removes a distinct extension.
FIN H order_key(Key key, int j) {
    return (H((j&3)>=PREFER)<<63) | (H(key>>SHIFT)<<24) | (H(j/4)<<SHIFT) | (key&MASK);
}
FIN bool same(const S *x, U a, U b) {
    const S *p=x+(a>>SHIFT)*L, *q=x+(b>>SHIFT)*L;
    int i=a&MASK,j=b&MASK;
    for(int k=0;k<L;k++)
        if((k==i ? -p[k] : p[k]) != (k==j ? -q[k] : q[k])) return false;
    return true;
}
FIN void merge_keys(const H *order, int w, const H *hash, const S *x,
                    U *select, H *seen) {
    int n=0;
    for(int j=0;j<K*w && n<w;j++) {
        U code=U(order[j])&0xffffffu;
        H h=hash[code>>SHIFT]^tag(code&MASK);
        bool dup=false;
        for(int r=0;r<n;r++)
            if(seen[r]==h && same(x,code,select[r])) {dup=true;break;}
        if(!dup) {seen[n]=h;select[n++]=code;}
    }
    // A narrow common frontier may have fewer than w unique children.
    for(int j=n;j<w;j++) select[j]=select[j-n];
}

FIN int lag_after(const S *x, const short *c, int site, int k) {
    if(k==0) return 0;
    int l=site>=k ? x[site-k] : 0, r=site+k<L ? x[site+k] : 0;
    return int(c[k])-2*int(x[site])*(l+r);
}

// The site field makes valid keys on disjoint strips distinct.
// An entry at local rank i has global rank i plus the number of smaller
// entries in all other strips. Truncation to each local top K is exact.
FIN void emit_rank(const Key *winners, int side, int keep, int i, Key *dst) {
    Key key=winners[side*256+i];
    int rank=i;
    #pragma unroll
    for(int strip=0;strip<STRIPS;++strip) if(strip!=side) {
        const Key *other=winners+strip*256;
        int lo=0,hi=keep;
        while(lo<hi) {
            int mid=(lo+hi)/2;
            if(other[mid]<key) lo=mid+1; else hi=mid;
        }
        rank+=lo;
    }
    if(rank<keep) dst[rank]=key;
}

#ifdef CPU_ONLY
// Native emulator. These loops exercise the same change, mask, pricing
// and de-duplication rules without using a CUDA context. The warp
// version is cross-checked on the device against validate_merge().
extern "C" void expand(int blocks, const S *x, const short *c, const S *start,
        int prev, const B *table, int keep, Key *out, Key *debug, int dump) {
    std::vector<Key> holder(L);
    std::vector<Row> buffer(PLANES*L);
    for(int a=0;a<blocks;a++) {
        U z[STORAGE];
        Key *keys=holder.data();
        Row (*row)[L]=reinterpret_cast<Row (*)[L]>(buffer.data());
        std::fill(z,z+STORAGE,ONE);
        for(int j=0;j<G;++j) z[OFFSET+j]=pack8(x+a*L+j*8);
        int count[PLANES]={};
        for(int b=0;b<PLANES;b++) for(int k=1;k<L;k++) {
            Row r=make_row(k,c[a*L+k],table+STRIDE*b);
            if(active(r)) row[b][count[b]++]=r;
        }
        for(int i=0;i<L;i+=8) {
            U sum[8]={},bad0=0,bad1=0;
            for(int b=0;b<PLANES;b++)
                expand8(z,row[b],count[b],i,7*b,sum,bad0,bad1);
            rank8(x+a*L,start+(a/prev)*L,i,keys+i,sum,bad0,bad1);
        }
        if(dump) std::copy(keys,keys+L,debug+a*L);
        if constexpr(STRIPS==1) {
            std::partial_sort(keys,keys+keep,keys+L);
            std::copy(keys,keys+keep,out+a*keep);
        } else {
            Key win[STRIPS*256];
            for(int side=0;side<STRIPS;side++) {
                Key *p=keys+side*(L/STRIPS);
                std::partial_sort(p,p+keep,p+L/STRIPS);
                std::copy(p,p+keep,win+side*256);
            }
            for(int side=0;side<STRIPS;side++)
                for(int j=0;j<keep;j++)emit_rank(win,side,keep,j,out+a*keep);
        }
    }
}
extern "C" void choose(int blocks,const Key *in,const H *hash,const S *x,int w,U *out) {
    for(int a=0;a<blocks;a++) {
        H order[1024], seen[256];
        for(int j=0;j<w*K;j++) order[j]=order_key(in[a*w*K+j],j);
        std::sort(order,order+w*K);
        merge_keys(order,w,hash+a*w,x+a*w*L,out+a*w,seen);
    }
}
extern "C" void advance(int blocks,const S *x,const short *c,const H *h,
          const U *pick,int w,int prev,S *xo,short *co,H *ho,U *metric){
    for(int a=0;a<blocks;a++){
        int site=pick[a]&MASK, p=(a/w)*prev+(prev==1?0:int(pick[a]>>SHIFT));
        int m=0,cnt=0;
        for(int k=0;k<L;k++) {
            int v=lag_after(x+p*L,c+p*L,site,k);
            co[a*L+k]=short(v);
            xo[a*L+k]=S(k==site ? -x[p*L+k] : x[p*L+k]);
            if(mag(v)>m) {m=mag(v);cnt=1;}
            else if(mag(v)==m && k) ++cnt;
        }
        ho[a]=h[p]^tag(site);metric[a]=(U(m)<<METRIC)|U(cnt);
    }
}
#else
#if N_BITS == 65536 || defined(STAGED)
// Price each lag once per parent, then let the four or eight
// site strips consume the same compacted rows in separate blocks.
// The two streams are bounded by L rows each, including adversarial words.
extern "C" __global__ void make_lists(const S *words, const short *corr,
        const B *table, U *packed, Row *rows, U *lengths) {
    __shared__ U count[PLANES];
    int tid=threadIdx.x,lane=tid&31,b=blockIdx.x;
    if(tid<PLANES)count[tid]=0;
    const S *x=words+b*L;
    for(int i=tid;i<G;i+=blockDim.x)packed[b*G+i]=pack8(x+i*8);
    __syncthreads();
    for(int k=tid;k<L;k+=blockDim.x) {
        int c=corr[b*L+k];
        #pragma unroll
        for(int plane=0;plane<PLANES;plane++) {
            Row row=k ? make_row(k,c,table+STRIDE*plane) : Row{0,0};
            const U mask=__ballot_sync(~0u,active(row));
            U pos=0;
            if(mask&&!lane)pos=atomicAdd(count+plane,__popc(mask));
            pos=__shfl_sync(~0u,pos,0);
            if(active(row))rows[(b*PLANES+plane)*L+pos+__popc(mask&((1u<<lane)-1u))]=row;
        }
    }
    __syncthreads();
    if(tid<PLANES)lengths[b*PLANES+tid]=count[tid];
}

extern "C" __global__ void expand(const S *words, const S *orig, int prev,
             const U *packed, const Row *rows, const U *lengths, int keep,
             Key *shortlist, Key *debug, int dump) {
    __shared__ U z[G+2], minima[32], where[32], owner;
    __shared__ Row tile[1024];
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int b=blockIdx.x/STRIPS, side=blockIdx.x%STRIPS;
    const int site=(side*LANES+tid)*8;
    const S *x=words+b*L, *start=orig+(b/prev)*L;
    for(int j=tid;j<G;j+=LANES)z[j+1]=packed[b*G+j];
    if(!tid)z[0]=z[G+1]=ONE;
    __syncthreads();
    U sum[8]={},bad0=0,bad1=0;
    #pragma unroll 1
    for(int plane=0;plane<PLANES;plane++){
        const int stream=b*PLANES+plane;
        const int count=lengths[stream];
        for(int off=0;off<count;off+=1024) {
            int num=count-off<1024 ? count-off : 1024;
            if(tid<num)tile[tid]=rows[stream*L+off+tid];
            __syncthreads();
            expand8(z,tile,num,site,7*plane,sum,bad0,bad1);
            __syncthreads();
        }
    }
    // Reduce cost in 32 bits. For ties, the first lane with that cost
    // also holds the lowest site. Only the retained keys need 64 bits.
    U prices[8];
    #pragma unroll
    for(int j=0;j<8;j++) {
        U v=site_price(x,start,site,j,sum,bad0,bad1);
        prices[j]=v;
        if(dump)debug[b*L+site+j]=make_key(v,site+j);
    }
    for(int r=0;r<keep;r++){
        U best=~0u;
        #pragma unroll
        for(int j=0;j<8;j++)best=prices[j]<best ? prices[j] : best;
        U wmin=__reduce_min_sync(~0u,best);
        U lanes=__ballot_sync(~0u,best==wmin);
        if(!lane) {
            minima[warp]=wmin;
            where[warp]=32*warp+__ffs(lanes)-1;
        }
        __syncthreads();
        if(!warp){
            U mine=minima[lane],m=__reduce_min_sync(~0u,mine);
            U winners=__ballot_sync(~0u,mine==m);
            if(!lane)owner=where[__ffs(winners)-1];
        }
        __syncthreads();
        if(tid==owner) {
            U matches=0;
            #pragma unroll
            for(int j=0;j<8;j++)matches|=U(prices[j]==best)<<j;
            int idx=__ffs(matches)-1;
            shortlist[blockIdx.x*256+r]=make_key(best,site+idx);
            #pragma unroll
            for(int j=0;j<8;j++)if(j==idx)prices[j]=~0u;
        }
    }
}

extern "C" __global__ void combine(const Key *shortlist, int keep, Key *out) {
    int b=blockIdx.x;
    for(int j=threadIdx.x;j<STRIPS*keep;j+=blockDim.x) {
        int side=j/keep;
        emit_rank(shortlist+b*STRIPS*256,side,keep,j-side*keep,out+b*keep);
    }
}

#else
// A block owns one parent. Reuse its entire packed sign array across
// all site strips, keeping only eight running prices per lane.
// A compact list omits only rows with all prices and failure flags zero.
extern "C" __global__ void expand(const S *words, const short *corr, const S *orig,
         int prev, const B *table, int keep, U *out, U *debug, int dump) {
    __shared__ U z[STORAGE], mins[LANES/32], value;
    __shared__ U winner[STRIPS*256];
    __shared__ Row row[TILE];
    __shared__ int count;
    int b=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const S *x=words+b*L,*start=orig+(b/prev)*L;
    for(int i=tid;i<G;i+=LANES) {
        if constexpr(!COMPACT)z[i]=z[2*G+i]=ONE;
        z[OFFSET+i]=pack8(x+i*8);
    }
    if(!tid) {
        if constexpr(COMPACT)z[0]=z[G+1]=ONE;
        else z[3*G]=ONE;
    }
    #pragma unroll 1
    for(int strip=0;strip<STRIPS;++strip) {
        U keys[8],sum[8]={},bad0=0,bad1=0;
        const int site=(strip*LANES+tid)*8;
        // Reuse shared rows for sparse high digits and different lag
        // tiles. Pass 0 is preceded by a barrier before the first write.
        #pragma unroll 1
        for(int pass=0;pass<PLANES*TILES;pass++) {
            if(pass>0 || strip>0)__syncthreads();
            const int plane=pass/TILES, start_k=(pass%TILES)*TILE;
            if(!tid)count=0;
            __syncthreads();
            #pragma unroll 1
            for(int j=0;j<TILE/LANES;j++) {
                const int k=start_k+j*LANES+tid;
                Row r=k ? make_row(k,corr[b*L+k],table+STRIDE*plane) : Row{0,0};
                U mask=__ballot_sync(~0u,active(r));
                int pos=0;
                if(mask && !lane)pos=atomicAdd(&count,__popc(mask));
                pos=__shfl_sync(~0u,pos,0);
                if(active(r))row[pos+__popc(mask&((1u<<lane)-1u))]=r;
            }
            __syncthreads();
            expand8(z,row,count,site,plane*7,sum,bad0,bad1);
        }
        rank8(x,start,site,keys,sum,bad0,bad1);
        if(dump) {
            #pragma unroll
            for(int j=0;j<8;j++)debug[b*L+site+j]=keys[j];
        }
        for(int r=0;r<keep;r++) {
            U m=~0u;
            #pragma unroll
            for(int j=0;j<8;j++) m=keys[j]<m ? keys[j] : m;
            U part=__reduce_min_sync(~0u,m);
            if(!lane)mins[warp]=part;
            __syncthreads();
            if(!warp) {
                U win=__reduce_min_sync(~0u,lane<LANES/32 ? mins[lane] : ~0u);
                if(!lane) {
                    value=win;
                    if constexpr(STRIPS==1)out[b*keep+r]=win;
                    else winner[strip*256+r]=win;
                }
            }
            __syncthreads();
            U won=value;
            #pragma unroll
            for(int j=0;j<8;j++)if(keys[j]==won)keys[j]=~0u;
        }
    }
    if constexpr(STRIPS>1) {
        __syncthreads();
        if(tid<STRIPS*keep) {
            int side=tid/keep;
            emit_rank(winner,side,keep,tid-side*keep,out+b*keep);
        }
    }
}

#endif
#if PREFER == 4
// Cooperatively verify any hash collisions. Packed +/-1 bytes differ by
// 0xfe exactly on changed sites. Memory is word aligned in each sign row.
FIN bool equal_warp(const S *x, U a, U b) {
    const U *p = reinterpret_cast<const U *>(x+(a>>SHIFT)*L);
    const U *q = reinterpret_cast<const U *>(x+(b>>SHIFT)*L);
    U i=a&MASK, j=b&MASK;
    bool ok=true;
    for(int u=threadIdx.x&31; u<L/4; u+=32) {
        U v=p[u]^q[u];
        if(u==i/4) v ^= 254u << ((i&3)*8);
        if(u==j/4) v ^= 254u << ((j&3)*8);
        ok &= v==0;
    }
    return __all_sync(~0u,ok);
}
#endif

// Sort 4*w children in shared memory. Width must be a power of two.
extern "C" __global__ void choose(const Key *in,const H *hash,const S *x,int w,U *out){
    __shared__ H order[1024];
#if PREFER == 2
    __shared__ H seen[256];
#endif
    __shared__ U sel[256];
    int i=threadIdx.x,b=blockIdx.x;
    order[i]=order_key(in[b*w*K+i],i);
    __syncthreads();
    for(int size=2;size<=w*K;size<<=1) {
        for(int gap=size>>1;gap;gap>>=1) {
            int j=i^gap;
            if(i<j) {
                H a=order[i],c=order[j];
                if((i&size) ? a<c : a>c) {order[i]=c;order[j]=a;}
            }
            __syncthreads();
        }
    }
#if PREFER == 4
    // A child survives exactly when it is the first copy in sorted order.
    // Split the quadratic comparison over warps. Resolve real hash matches
    // against all signs, including commuting edits from different parents.
    __shared__ H tags[1024];
    __shared__ U first[1024];
    const H *parent=hash+b*w;
    const S *rows=x+b*w*L;
    U code=U(order[i])&0xffffffu;
    tags[i]=parent[code>>SHIFT]^tag(code&MASK);
    __syncthreads();
    int lane=i&31;
    for(int j=i/32;j<w*K;j+=blockDim.x/32) {
        bool dup=false;
        for(int r=0;r<j&&!dup;r+=32) {
            U equal=__ballot_sync(~0u,r+lane<j && tags[r+lane]==tags[j]);
            while(equal) {
                int earlier=r+__ffs(equal)-1;
                U a=U(order[earlier])&0xffffffu, c=U(order[j])&0xffffffu;
                if(equal_warp(rows,a,c)){dup=true;break;}
                equal&=equal-1;
            }
        }
        if(!lane)first[j]=!dup;
    }
    __syncthreads();
    if(!i) {
        int n=0;
        for(int j=0;j<w*K&&n<w;j++) if(first[j])sel[n++]=U(order[j])&0xffffffu;
        for(int j=n;j<w;j++)sel[j]=sel[j-n];
    }
#else
    if(!i) merge_keys(order,w,hash+b*w,x+b*w*L,sel,seen);
#endif
    __syncthreads();
    if(i<w)out[b*w+i]=sel[i];
}

extern "C" __global__ void advance(const S *x,const short *c,const H *h,
          const U *pick,int w,int prev,S *xo,short *co,H *ho,U *metric){
    __shared__ int maxima[8], counts[8], top;
    int a=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    int site=pick[a]&MASK, p=(a/w)*prev+(prev==1 ? 0:int(pick[a]>>SHIFT));
    int m=0, cnt=0;
    #pragma unroll
    for(int k=tid;k<L;k+=256) {
        int v=lag_after(x+p*L,c+p*L,site,k);
        co[a*L+k]=short(v);
        xo[a*L+k]=S(k==site ? -x[p*L+k] : x[p*L+k]);
        if(mag(v)>m) {m=mag(v);cnt=1;}
        else if(mag(v)==m && k) ++cnt;
    }
    int part=__reduce_max_sync(~0u,m);
    if(!lane)maxima[warp]=part;
    __syncthreads();
    if(!warp) {
        int v=__reduce_max_sync(~0u,lane<8 ? maxima[lane] : 0);
        if(!lane)top=v;
    }
    __syncthreads();
    part=__reduce_add_sync(~0u,m==top ? cnt : 0);
    if(!lane)counts[warp]=part;
    __syncthreads();
    if(!warp) {
        int sum=__reduce_add_sync(~0u,lane<8 ? counts[lane] : 0);
        if(!lane) {
            ho[a]=h[p]^tag(site);
            metric[a]=(U(top)<<METRIC)|U(sum);
        }
    }
}
#endif
'''

WITNESS = {
    1024: (22, 98424, (1019, 225, -1), [3, 144, 412, 479, 712]),
    2048: (31, 397116, (2027, 505, -1), [
        32, 117, 351, 456, 488, 631, 639, 1359, 1479, 1890, 1893, 1964, 2006, 2023, 2046]),
    4096: (45, 1587536, (4051, 939, -1), [
        68,207,218,318,445,465,660,661,724,750,758,826,836,861,1022,1116,1207,1763,
        2130,2137,2140,2141,2149,2163,2666,3107,3112,3296,3682,3804,3920,3950,3993,
        4082,4089,4095]),
    8192: (65, 6727992, (8179, 2026, -1), [
        7,14,98,106,149,192,199,246,253,277,352,353,504,540,556,
        590,597,651,785,958,1068,1090,1427,1448,1660,1741,1804,2340,2415,2573,
        2705,2764,2793,2870,3126,3128,3388,3441,3901,3997,4126,4143,4416,4492,4792,
        4974,5186,5202,5266,5369,5563,5654,5726,5852,5876,5912,5959,6112,6246,6271,
        6298,6447,6477,6483,6508,6557,6685,6706,6774,6811,6895,6943,7233,7238,7253,
        7385,7445,7584,7593,7613,7707,7887,7946,7990,8047,8088,8090,8117]),
    16384: (93, 26520364, (16361, 4030, -1), [
        32,110,136,265,285,441,460,482,495,603,670,894,898,938,
        1064,1106,1195,1201,1407,1415,1423,1456,1623,1847,1859,1933,1945,2038,
        2468,2487,2772,2943,2980,2981,3039,3077,3143,3225,3338,3376,3503,3546,
        3680,3685,3891,4014,4170,4503,4712,4721,4762,4900,4949,5074,5098,5163,
        5178,5588,5702,5785,5806,5828,5858,5899,5994,6033,6094,6119,6167,6328,
        6362,6472,6534,6636,6697,6767,6784,6893,6895,6913,6999,7056,7260,7321,
        7630,7675,7786,7981,8028,8096,8281,8290,8297,8301,8321,8682,8744,8880,
        9035,9131,9186,9299,9339,9343,9397,9645,9953,10171,10262,10289,10403,10573,
        10639,10663,10915,10981,10983,11244,11376,11540,11603,11771,11799,12241,12673,12790,
        12823,12826,12982,13083,13194,13201,13342,13384,13472,13808,13813,13854,13911,13986,
        14051,14286,14365,14407,14792,14864,14940,15041,15056,15058,15111,15117,15302,15516,
        15629,15655,15700,15865,15925,16016,16076,16090,16174,16192]),
    32768: (132, 105718964, (32633, 8100, -1), [
        152,154,162,368,387,417,420,555,761,777,782,819,828,852,
        887,907,941,1021,1068,1079,1222,1334,1360,1384,1407,1419,1422,1750,
        1804,1872,1911,1926,1987,2010,2032,2047,2102,2677,2697,2715,2879,2894,
        2963,3038,3084,3442,3511,3761,3918,3984,4028,4090,4331,4429,4468,4521,
        4535,4664,4675,5118,5155,5361,5396,5421,5784,5932,5988,6007,6087,6136,
        6291,6296,6607,6646,6726,6831,7043,7060,7092,7204,7258,7513,7598,7931,
        7941,8002,8020,8119,8122,8156,8236,8331,8343,8642,8676,8948,9030,9090,
        9299,9398,9431,9440,9583,9608,9630,9665,9709,9741,10340,10341,10582,10630,
        10713,11021,11062,11246,11249,11262,11316,11403,11438,11454,11673,11995,12150,12522,
        12541,12578,12634,12645,12828,12861,12949,13237,13428,13513,13622,13665,13711,13732,
        13999,14135,14158,14188,14231,14442,14481,14563,14642,15086,15237,15629,15887,15902,
        15935,16155,16172,16303,16344,16359,16378,16411,16416,16417,16426,16430,16673,16753,
        17102,17913,18009,18069,18198,18324,18464,18709,18999,19874,19984,20020,20111,20129,
        20272,20452,20504,20508,20768,20857,20969,21005,21546,21560,21619,21629,21697,21743,
        21869,21985,21990,22362,22425,22516,22645,22661,22904,22973,23011,23099,23136,23175,
        23193,23344,23496,23508,23533,23628,23732,23808,23813,23861,23906,23968,24059,24067,
        24071,24132,24142,24201,24530,24532,24551,24901,24914,25037,25260,25328,25357,25487,
        25941,26011,26039,26120,26151,26331,26377,26703,26831,26924,27080,27102,27178,27213,
        27253,27277,27317,27754,27762,27798,27826,27863,28138,28177,28311,28628,28692,28744,
        28817,28874,29249,29324,29385,29395,29478,29601,29840,29869,29912,29988,30050,30054,
        30119,30166,30371,30606,30608,30672,30722,30986,31039,31080,31183,31226,31243,31351,
        31371,31453,31465,31490,31635,31718,31755,31833,31875,31882,31885,31893,31917,31933,
        31944,32060,32073,32094,32142,32348,32402,32426,32492,32528,32563,32585,32604,32609,
        32624,32684,32731,32762]),
    65536: (188, 427202392, (65309, 16387, -1), [
        37,40,45,51,94,101,102,147,155,167,168,189,222,346,
        352,365,440,447,482,483,535,604,615,661,669,706,906,1069,
        1123,1179,1220,1285,1317,1348,1368,1446,1528,1585,1655,1733,1762,2014,
        2216,2218,2313,2362,2421,2423,2526,2550,2609,2628,2691,2719,2733,2817,
        2981,3033,3078,3112,3186,3214,3396,3438,3512,3516,3556,3833,3835,3988,
        4058,4240,4483,4807,4816,5160,5180,5230,5296,5307,5382,5397,5423,5522,
        5818,5891,6018,6344,6348,6821,6932,7033,7067,7098,7106,7653,7838,7848,
        7861,8229,8400,8547,8594,8694,9186,9226,9267,9287,9379,9508,9643,10135,
        10186,10254,10327,10513,10675,11050,11128,11180,11218,11254,11264,11347,11541,11897,
        12008,12264,12436,12438,12444,12570,12790,12817,12936,13223,13400,13415,13416,13474,
        13523,13594,13747,13823,14302,14310,14629,14747,14809,15044,15184,15327,15486,15600,
        15772,15778,16007,16070,16176,16205,16243,16313,16373,16425,16523,16801,16992,17099,
        17249,17297,17526,17555,17565,17696,17703,17876,17974,18162,18207,18229,18235,18287,
        18339,18341,18373,18422,18541,18660,18785,18900,19098,19186,19247,19339,19505,19708,
        19737,19783,19955,20071,20304,20309,20365,20375,20407,20498,20639,20728,20952,20995,
        20998,21010,21112,21212,21229,21433,21515,21566,21918,22133,22354,22391,22421,22426,
        22459,22464,22492,22829,22896,22958,23111,23128,23313,23322,23366,23374,23732,23749,
        23769,23807,23898,23909,23930,23972,24171,24464,24489,24783,24804,24988,25042,25048,
        25291,25334,25394,25639,25983,25999,26012,26089,26118,26138,26235,26350,26352,26410,
        26583,26616,26674,26723,26945,26987,27248,27333,27577,27882,28170,28227,28251,28406,
        28639,28896,28942,29000,29263,29322,29406,29530,29699,29712,29986,30082,30153,30159,
        30700,30962,30999,31105,31164,31242,31414,31565,31806,32039,32236,32309,32317,32325,
        32326,32340,32365,32389,32398,32412,32416,32435,32436,32439,32440,32472,32516,32531,
        32921,33083,33125,33375,33380,33499,33627,33749,33833,33911,34334,34627,34728,34786,
        34878,34997,35150,35213,35292,35518,35621,35794,35937,35979,35994,36180,36416,36665,
        36721,37243,37268,37496,37565,38054,38158,38309,38537,38556,38691,38954,39028,39502,
        39516,39547,39568,39693,39763,39819,40017,40082,40107,40165,40275,40388,40398,40426,
        40607,40727,40867,40875,40943,41077,41124,41159,41220,41261,41288,41548,41713,41715,
        41761,41921,41973,42099,42111,42146,42204,42233,42320,42421,42490,42563,42601,42735,
        43002,43139,43165,43166,43199,43270,43349,43472,43520,43531,43560,43643,43712,43908,
        43999,44215,44374,44382,44409,44449,44514,44640,44910,44987,45116,45183,45365,45537,
        45724,45743,45898,46009,46155,46166,46389,46521,46709,46811,46880,46966,47047,47216,
        47225,47404,47576,47688,47925,48095,48147,48257,48380,48519,48581,48709,48768,48901,
        49098,49113,49538,49547,49555,49623,49761,49818,49892,49954,49996,50341,50388,50462,
        50556,50592,50677,50721,51088,51210,51575,51584,51609,51774,51831,51838,52041,52087,
        52290,52390,52441,52498,52574,52771,52774,53127,53133,53329,53332,53362,53501,53542,
        53803,53865,54136,54290,54326,54443,54474,54760,54781,54834,54935,55067,55096,55128,
        55163,55367,55388,55396,55419,55496,55523,55850,55954,56285,56694,56712,57067,57075,
        57336,57533,57596,57936,57979,58001,58098,58103,58274,58322,58382,58403,58529,58559,
        58748,59109,59171,59202,59339,59349,59366,59474,59618,59726,59797,59832,59999,60182,
        60249,60290,60371,60554,60800,60861,60913,60951,60960,61236,61331,61362,61366,61368,
        61460,61467,61551,61788,61903,62134,62147,62165,62195,62304,62327,62385,62402,62470,
        62487,62541,62591,62627,62700,62714,62744,62777,62834,62962,63051,63118,63138,63270,
        63276,63289,63350,63461,63515,63535,63584,63634,63658,63682,63804,63854,63916,63934,
        64060,64070,64272,64287,64291,64409,64496,64505,64507,64562,64666,64675,64750,64799,
        64853,64889,64906,64955,64965,64975,64999,65029,65071,65250,65279,65301,65310,65396,
        65434,65442,65449,65459,65486,65490,65497,65499,65517,65528]),
}
PRIMES = {1024: (1009, 1019, 997, 1021, 1031), 2048: (2027, 2017, 2011, 2053),
          4096: (4051, 4091, 4021), 8192: (8179, 8209, 8147, 8111),
          16384: (16361,16301,16349,16267),
          32768: (32633,32693,32611,32653), 65536: (65309,65327,65393,65447)}
DEPTHS = {1024: (11, 13, 9, 16), 2048: (21, 25, 17), 4096: (42, 55), 8192: (90, 82, 98),
          16384: (164, 176, 152), 32768: (328, 352, 304), 65536: (656,704,608)}
LIMIT = {1024: 3, 2048: 10, 4096: 6, 8192: 4, 16384: 1, 32768: 2, 65536: 7}


def index_bits(n):
    return 16 if n==65536 else 15 if n==32768 else (14 if n>=8192 else 12)


def metric_bits(n):
    return 16 if n==65536 else 15 if n==32768 else (14 if n==16384 else 13)


def bins(n):
    return 384 if n==65536 else 256 if n>=16384 else 128


def horizon(n):
    if n>=16384:
        return 736 if n==65536 else 448 if n==32768 else 224
    return 112 if n==8192 else 64


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


@lru_cache(maxsize=128)
def field(p, z):
    check(z in (-1, 1) and p > 2 and all(p%i for i in range(2,math.isqrt(p)+1)), "bad prime or sign")
    a = np.full(p, -1, np.int8)
    a[np.arange(1,p)**2 % p] = 1
    a[0] = z
    return a


def start(n, recipe):
    p,r,z = recipe
    return field(p,z)[(r+np.arange(n)) % p]


def corr(x):
    n = x.shape[-1]
    a = np.rint(np.fft.irfft(abs(np.fft.rfft(x, n*2))**2)[..., :n])
    a[..., 0] = 0
    return np.ascontiguousarray(a, dtype=np.int16)


def hexadecimal(x):
    return np.packbits(x>0).tobytes().hex()


def exact(x):
    # Independent signed products and XOR/popcount, ignoring lag zero.
    n = len(x)
    b = int(hexadecimal(x), 16)
    c = np.fromiter((n-k-2*((b^(b>>k))&((1<<(n-k))-1)).bit_count()
                     for k in range(1,n)), dtype=np.int64)
    signs = x.astype(np.int32)
    check(np.array_equal(c, np.correlate(signs, signs, "full")[n:]), "integer verifiers disagree")
    p = int(abs(c).max())
    return p, int((abs(c)==p).sum()), int(c @ c), c


# Optional host accelerator. The GPU kernels and their metrics are unchanged.
NATIVE = r"""
// Direct signed products and independent 64-bit XOR/popcount.
#include <cstdint>
using Word = std::uint64_t;
extern "C" int exact_lags(const std::int8_t *x, int n, std::int64_t *out) {
    if (n < 2 || n > 65536) return -1;
    // A trailing zero word supports unaligned loads at the far end.
    Word bits[1025] = {};
    for (int i=0; i<n; ++i) {
        if (x[i]!=-1 && x[i]!=1) return -2;
        if (x[i]>0) bits[i>>6] |= Word(1) << (i&63);
    }
    for (int k=1; k<n; ++k) {
        int m=n-k, total=0;
        for (int j=0; j<m; ++j) total+=int(x[j])*int(x[j+k]);
        int off=k>>6, r=k&63, errors=0;
        for (int j=0; j<(m+63)/64; ++j) {
            Word block=bits[j+off] >> r;
            if (r) block |= bits[j+off+1] << (64-r);
            Word mismatch=bits[j]^block;
            int left=m-j*64;
            if (left<64) mismatch &= (Word(1)<<left)-1;
            errors+=__builtin_popcountll(mismatch);
        }
        if (total != m-2*errors) return k;
        out[k-1]=total;
    }
    return 0;
}

extern "C" void all_edits(const std::int8_t *padded, const std::int16_t *c,
                          const std::int8_t *origin, const std::uint16_t *prices,
                          int n, int bins, int cap, int bits, int wide, Word *out) {
    // Independent scalar definition. Visit every lag of every unlocked
    // site without the packed shuffles, active-row list, or strip merge.
    const auto *x=padded+n;
    const std::uint32_t ceiling=wide ? 0xfffffffeu : (0xffffffffu>>bits)-1;
    for(int i=0;i<n;i++) {
        if(x[i]!=origin[i]) {
            out[i]=wide ? ~Word(0) : 0xffffffffu;
            continue;
        }
        std::uint32_t score=0;
        int peak=0;
        for(int k=1;k<n;k++) {
            const int value=c[k]-2*int(x[i])*(int(x[i-k])+int(x[i+k]));
            const int mag=value<0 ? -value : value;
            if(mag>peak)peak=mag;
            score+=prices[((k-1)/64)*bins+(mag>=bins ? bins-1 : mag)];
        }
        const std::uint32_t rank=peak<=cap ? 0 : (score>=ceiling ? ceiling : score+1);
        out[i]=(Word(rank)<<bits)|std::uint32_t(i);
    }
}
"""


def native_verifier(folder):
    """Compile the optional host-only double check in a private temporary directory."""
    src = folder/"lags.cpp"
    lib = folder/("lags.dll" if os.name=="nt" else "lags.so")
    src.write_text(NATIVE, encoding="ascii")
    cc = shutil.which("c++") or shutil.which("g++")
    check(cc,"native verification needs c++ or g++")
    flags = ["-std=c++17","-O3","-march=native","-shared"]
    flags += ["-static"] if os.name=="nt" else ["-fPIC"]
    subprocess.run([cc,*flags,str(src),"-o",str(lib)],check=True)
    module = ct.CDLL(str(lib.resolve()))
    fn = module.exact_lags
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_void_p,ct.c_int,ct.c_void_p]

    def verify(x):
        check(x.ndim==1 and x.dtype==np.int8,"expected signed bytes")
        x=np.ascontiguousarray(x)
        n=len(x)
        check(2<=n<=65536,"invalid word length")
        c=np.empty(n-1,dtype=np.int64)
        status=fn(x.ctypes.data,n,c.ctypes.data)
        check(status==0,f"native integer verification failed ({status})")
        a=abs(c)
        p=int(a.max())
        return p,int((a==p).sum()),int(c@c),c

    probe = module.all_edits
    probe.restype = None
    probe.argtypes = [ct.c_void_p]*4+[ct.c_int]*5+[ct.c_void_p]

    def all_edits(x,c,origin,prices,t,wide=False):
        n=len(x)
        check(len(prices) in (1,2) and prices.shape[1:]==(n//64,bins(n)),"invalid price geometry")
        check(x.shape==origin.shape==c.shape==(n,) and n in PRIMES,"invalid sign geometry")
        weights=np.array(prices[0]&127,dtype=np.uint16,order="C")
        if len(prices)==2:
            weights+=prices[1].astype(np.uint16)<<7
        out=np.empty(n,dtype=np.uint64)
        pad=np.ascontiguousarray(np.pad(x,(n,n)),np.int8)
        c=np.ascontiguousarray(c,np.int16)
        origin=np.ascontiguousarray(origin,np.int8)
        probe(pad.ctypes.data,c.ctypes.data,origin.ctypes.data,weights.ctypes.data,
              n,bins(n),t,index_bits(n),int(wide or n==65536),out.ctypes.data)
        return out

    verify.all_edits=all_edits
    return verify


def validate_native(verify,n):
    # Include lags ending on and next to a 64-bit boundary. The constant
    # word also checks the accumulators far beyond ordinary peak levels.
    rng=np.random.default_rng(20261216+n)
    for x in (witness(n),np.ones(n,dtype=np.int8),
              rng.choice(np.array([-1,1],dtype=np.int8),n)):
        reference=exact(x)
        got=verify(x)
        check(reference[:3]==got[:3] and np.array_equal(reference[3],got[3]),
              "host integer check did not match reference")


def canonical(x):
    alt = 1-2*(np.arange(len(x), dtype=np.int32)&1)
    return min(hexadecimal(a*a[0]*b) for a in (x, x[::-1]) for b in (1, alt))


@lru_cache(maxsize=12)
def tables(n, t, profile="pilot", last=None):
    # Fixed h-step lag model. h is decremented once per layer.
    k = np.arange(32, n, 64)[:,None]
    m = n-k
    d = np.maximum(n-2*k, 0)
    e = 2*(m-d)
    c = np.arange(bins(n))
    pos = np.minimum((m+c)/2.,m)
    neg = m-pos
    pp = pos*np.maximum(0,pos-1)/(m*(m-1))
    nn = neg*np.maximum(0,neg-1)/(m*(m-1))
    law = np.array([d*pp, e*pos/m, n-d-e+d*(1.-pp-nn), e*neg/m, d*nn])/n
    cap=t+int(profile=="relaxed")
    soft=.4 if profile in ('four','precise') else .25
    v = np.broadcast_to((c<=cap)*1.+soft*(c==cap+1),pos.shape)
    rows = []
    for h in range((horizon(n) if last is None else last)+1):
        # The exact above-cap flag is independent of the quantized price.
        if profile=="pilot":
            price = np.minimum(127, np.rint(-24*np.log(np.maximum(1.e-14,v))))
        else:
            scale = 32 if profile=='precise' and h>=8 else 1
            price = np.rint((-24*scale)*np.log(np.maximum(1.e-160,v)))
            # The fixed-horizon model can have exact zeros. Keep a slope
            # when even the maximal h future changes cannot meet the cap.
            gap = np.maximum(0,c-cap-2*h*(1+(k<n//2)))
            price = np.where((gap>0)&(v<1.e-120),9000+100*gap,price)
            price = np.minimum(16383,price)
        if h == 0:
            price = np.broadcast_to(np.where(c<=t,0,np.where(c==t+1,1,127)),v.shape)
        digits=price.astype(np.int32)
        base=((digits&127) | ((c>t)*128)).astype(np.uint8)
        rows.append([base] if profile=="pilot" else [base,(digits>>7).astype(np.uint8)])
        v = sum(a*v[:,np.minimum(bins(n)-1,abs(c+2*j-4))] for j,a in enumerate(law))
    return np.ascontiguousarray(rows, dtype=np.uint8)


class Engine:
    def __init__(self, n, cpu, folder=None, profile="pilot"):
        self.verify=exact
        self.profile=profile
        self.prefer=4 if profile in ("four","precise") else 2
        planes=1 if profile=="pilot" else 2
        self.n = n
        self.cpu = cpu
        check(profile!="precise" or n in (32768,65536),"precise requires a supported staged length")
        self.staged = n==65536 or profile=="precise"
        self.keytype = np.uint64 if self.staged else np.uint32
        flags=[f"-DN_BITS={n}",f"-DPLANES={planes}",f"-DPREFER={self.prefer}"]
        if self.staged:
            flags.append("-DSTAGED=1")
        if cpu:
            self.xp = np
            lib = folder / ("rtx_"+str(n)+(".dll" if os.name=="nt" else ".so"))
            src = folder / "simulate.cpp"
            src.write_text(CUDA, encoding="ascii")
            cc = shutil.which("c++") or shutil.which("g++")
            check(cc, "host emulation requires c++ or g++")
            args = [cc,"-std=c++17","-DCPU_ONLY",*flags,"-O3","-march=native","-shared"]
            args += ["-static"] if os.name=="nt" else ["-fPIC"]
            subprocess.run(args+[str(src),"-o",str(lib)], check=True)
            self.module = ct.CDLL(str(lib.resolve()))
            self.fn = {s:getattr(self.module,s) for s in ("expand","choose","advance")}
            for f in self.fn.values():
                f.restype = None
        else:
            import cupy as cp
            self.xp = cp
            self.module = cp.RawModule(code=CUDA, options=("--std=c++17",*flags))
            names=("expand","choose","advance")
            if self.staged:
                names+=("make_lists","combine")
            self.fn = {s:self.module.get_function(s) for s in names}
        self.cache = {}

    def call(self, name, grid, block, *args):
        if self.cpu:
            check(all(isinstance(v,int) or v.flags.c_contiguous for v in args), "noncontiguous array")
            self.fn[name](int(grid), *[v if isinstance(v,int) else ct.c_void_p(v.ctypes.data) for v in args])
        else:
            self.fn[name]((int(grid),), (int(block),), tuple(np.int32(v) if isinstance(v,int) else v for v in args))

    def get(self, v):
        return v if self.cpu else self.xp.asnumpy(v)

    def costs(self,t,last=None):
        # Cross-strip and oracle tests use just a few horizons. Avoid
        # building a full second bank solely for a two-layer check.
        key=(t,last)
        if key not in self.cache:
            self.cache[key] = self.xp.asarray(tables(self.n,t,self.profile,last))
        return self.cache[key]

    def run(self, x, t, depth, w, audit=False, forecast=100):
        xp = self.xp
        batch,n = x.shape
        check(n==self.n and w in (8,16,32,64,128,256) and 1<=depth<=horizon(n) and 1<=t<=(210 if n==65536 else 150 if n>=32768 else 100),"bad dimensions")
        check(0 < batch <= 256 and np.all(abs(x)==1), "invalid start")
        x = np.ascontiguousarray(x, np.int8)
        z = xp.asarray(x)
        bank = self.costs(t, max(1,(forecast+50)//100) if depth==2 else None)
        nrow = batch*w
        old = (z, xp.asarray(corr(x)), xp.zeros(batch, xp.uint64))
        def buffers():
            return (xp.empty((nrow,n), xp.int8), xp.empty((nrow,n), xp.int16), xp.empty(nrow,xp.uint64))
        arrays = [buffers(), buffers()]
        keys = xp.empty(nrow*4, self.keytype)
        if self.staged and not self.cpu:
            check(batch<=16,"reduce --batch to 16 or less for staged expansion")
            strips=n//8192
            planes=bank.shape[1]
            packed=xp.empty((nrow,n//8),xp.uint32)
            rows=xp.empty((nrow,planes,n),xp.uint64)
            lengths=xp.empty((nrow,planes),xp.uint32)
            winners=xp.empty((nrow,strips,256),self.keytype)
        path = xp.empty((depth,batch,w), xp.uint32)
        record = xp.empty_like(path)
        debug = xp.empty((nrow if audit else 1,n), self.keytype)
        prev = 1
        for step in range(depth):
            dst = arrays[step&1]
            h=depth-step-1
            costs=bank[min(horizon(n),max(int(h>0),(h*forecast+50)//100))]
            count=batch*prev
            take=w if step==0 else 4
            if self.staged and not self.cpu:
                self.call("make_lists",count,256,old[0],old[1],costs,packed,rows,lengths)
                self.call("expand",count*strips,1024,old[0],z,prev,packed,rows,lengths,
                          take,winners,debug,int(audit))
                self.call("combine",count,128 if take==4 else 1024,winners,take,keys)
            else:
                self.call("expand",count,min(1024,n//8),old[0],old[1],z,prev,costs,
                          take,keys,debug,int(audit))
            if step==0:
                path[step] = keys[:nrow].reshape(batch,w) & np.uint32((1<<index_bits(n))-1)
            else:
                self.call("choose", batch, 4*w, keys,old[2],old[0],w,path[step])
            self.call("advance", nrow, 256, *old, path[step], w, prev, *dst, record[step])
            if audit:
                audit_layer(self, x, old, dst, costs, path[step], record[step],
                            keys, debug, prev, w, t)
            old = dst
            prev = w
        return self.get(path), self.get(record)

def oracle_keys(x,c,origin,prices,t,sites=None,wide=False):
    n=len(x)
    wide=wide or n==65536
    k=np.arange(1,n)[None,:]
    lut=(k-1)//64
    pad=np.pad(x,(n,n))
    dtype=np.uint64 if wide else np.uint32
    locked=np.iinfo(dtype).max
    out=np.full(n,locked,dtype=dtype)
    weights=(prices[0]&127).astype(np.int64)
    if len(prices)==2:
        weights+=128*prices[1].astype(np.int64)
    sites=np.arange(n) if sites is None else np.asarray(sites)
    for base in range(0,len(sites),64):
        i=sites[base:base+64,None]
        y=c[1:]-2*x[i]*(pad[n+i-k]+pad[n+i+k])
        a=np.abs(y)
        cost=weights[lut,np.minimum(bins(n)-1,a)].sum(axis=1)
        # Test the actual cap, independent of the high bit in prices.
        fail=np.any(a>t,axis=1)
        shift=index_bits(n)
        ceiling=0xfffffffe if wide else (1<<(32-shift))-2
        value=np.minimum(ceiling,np.where(fail,cost+1,0))*(1<<shift)+i[:,0]
        unlocked=x[i[:,0]]==origin[i[:,0]]
        out[i[unlocked,0]]=value[unlocked]
    return out


def audit_layer(eng, raw, old, new, costs, picks, quality, out, debug, prev, w, t):
    batch,n=raw.shape
    x,c,h=map(eng.get,old)
    y,e,g=map(eng.get,new)
    sel,val,buf,detail,tab=map(eng.get,(picks,quality,out,debug,costs))
    take=w if prev==1 else 4
    keys=buf[:batch*prev*take].reshape(batch,prev,take)
    for b in range(batch):
        for r in range(prev):
            j=b*prev+r
            if r==0:
                args=(x[j],c[j],raw[b],tab,t)
                if hasattr(eng.verify,"all_edits"):
                    expect=eng.verify.all_edits(*args,wide=eng.staged)
                    # Keep the independent NumPy check at all sites for
                    # 1024, and across both boundaries of every strip.
                    sites=np.arange(n) if n<=1024 else np.unique(np.r_[
                        np.linspace(0,n-1,64,dtype=int),np.arange(0,n,8192),
                        np.arange(8191,n,8192),np.flatnonzero(x[j]!=raw[b])])
                    check(np.array_equal(expect[sites],oracle_keys(*args,sites=sites,wide=eng.staged)[sites]),
                          "native oracle and NumPy disagree")
                else:
                    expect=oracle_keys(*args,wide=eng.staged)
                check(np.array_equal(expect,detail[j]),f"packed prices disagree at N={n}")
            check(np.array_equal(np.sort(detail[j])[:take],keys[b,r]),"top edits disagree")
        shift=index_bits(n)
        candidates=sorted((j>=eng.prefer,int(keys[b,r,j])>>shift,r,int(keys[b,r,j])&((1<<shift)-1))
                          for r in range(prev) for j in range(take))
        seen=set()
        options=[]
        for _,_,r,i in candidates:
            row=x[b*prev+r].copy()
            row[i]*=-1
            if row.tobytes() in seen:
                continue
            seen.add(row.tobytes())
            options.append(((r<<shift)+i,row))
            if len(options)==w:
                break
        for r in range(w):
            j=b*w+r
            q,row=options[r%len(options)]
            check(q==sel[b,r] and np.array_equal(row,y[j]), "frontier selection mismatch")
            check(np.array_equal(e[j],corr(row)), "incremental correlation mismatch")
            check(int(g[j])==(int(h[b*prev+(int(q)>>shift)])^tag(int(q)&((1<<shift)-1))),
                  "edit fingerprint mismatch")
            a=abs(e[j,1:])
            check(int(val[b,r])==int(a.max())*(1<<metric_bits(n))+int((a==a.max()).sum()),"bad reported peak")


def reconstruct(path, b, layer, pos, n=1024):
    edits=[]
    w=path.shape[-1]
    for h in range(layer,-1,-1):
        q=int(path[h,b,pos])
        pos,site=divmod(q,1<<index_bits(n))
        check(pos<w and (h or not pos), "invalid predecessor")
        edits.append(site)
    check(len(edits)==len(set(edits)), "repeated edit")
    return list(reversed(edits))


def witness(n):
    t,energy,recipe,edits=WITNESS[n]
    x=start(n,recipe)
    x[edits]*=-1
    p,num,e,c=exact(x)
    check((p,e)==(t,energy) and np.array_equal(c,corr(x)[1:]),"damaged known witness")
    return x


def tag(i):
    mask=(1<<64)-1
    x=((i+1)*0x9e3779b97f4a7c15)&mask
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
    x=((x^(x>>27))*0x94d049bb133111eb)&mask
    return x^(x>>31)


def validate_merge(eng, base):
    # First choices commute in pairs. Corrupting one parent's tag identity
    # (not its sign encoding) adds a real hash collision in that group.
    # Compare the retained codes with direct byte-for-byte de-duplication.
    n=eng.n
    shift=index_bits(n)
    xp=eng.xp
    w=128
    sites=[j*(n-1)//(w-1) for j in range(w)]
    parents=np.tile(base,(w,1))
    parents[np.arange(w),sites]*=-1
    hashes=np.asarray([tag(site) for site in sites],np.uint64)
    # Deliberately leave the parent hash unchanged after this extra edit.
    parents[2,n//2]*=-1
    keys=np.empty((w,4),eng.keytype)
    ordered=[]
    for r in range(w):
        for j in range(4):
            site=sites[r^(j+1)]
            price=5*j+r//32+1
            keys[r,j]=(price<<shift)|site
            ordered.append((j>=eng.prefer,price,r,site))
    seen=set()
    want=[]
    for _,_,r,site in sorted(ordered):
        y=parents[r].copy()
        y[site]*=-1
        if y.tobytes() not in seen:
            seen.add(y.tobytes())
            want.append((r<<shift)|site)
            if len(want)==w:
                break
    check(len(want)==w and ((3<<shift)|sites[2]) in want, "invalid collision control")
    picks=xp.empty(w,xp.uint32)
    eng.call("choose",1,4*w,xp.asarray(keys),xp.asarray(hashes),xp.asarray(parents),w,picks)
    check(np.array_equal(eng.get(picks),want), "duplicate or hash collision test failed")


def validate_strips(eng,x):
    # At the two largest lengths the first layer combines four or eight
    # disjoint lists. Plant two errors on opposite strips and on seams.
    n=eng.n
    pairs=((0,n-1),(8191,n//2),(8192,n-8192))
    if n==65536:
        pairs+=((16383,24576),(32767,40960),(49151,57344))
    starts=np.tile(x,(len(pairs),1))
    for y,sites in zip(starts,pairs):
        y[list(sites)]*=-1
    path,val=eng.run(starts,WITNESS[n][0],2,128)
    for b in range(len(starts)):
        h,j=map(int,np.unravel_index(val[:,b].argmin(),val[:,b].shape))
        edits=reconstruct(path,b,h,j,eng.n)
        y=starts[b].copy()
        y[edits]*=-1
        check(np.array_equal(y,x),"failed to repair a two-strip perturbation")
    print(f"Repaired {len(starts)} cross-strip pairs at width 128.",flush=True)


def validate(eng):
    n=eng.n
    x=witness(n)
    validate_merge(eng,x)
    if n>=32768:
        validate_strips(eng,x)
    t=WITNESS[n][0]
    y=x.copy()
    y[[0,7,n//2,n-1]]*=-1
    # A deliberately unstructured input also checks prices above 127,
    # the multi-tile sums and the locked-site mask in the second layer.
    rng=np.random.default_rng(n)
    z=(2*rng.integers(0,2,n)-1).astype(np.int8)
    # At h=8 exercise the finer price scale and 64-bit keys. The
    # second layer checks locked sites and the exact terminal rule.
    eng.run(np.stack([x,y,z]), t-1, 2, 8, audit=True,
            forecast=800 if eng.profile=="precise" else 100)
    print(f"Checked N={n}, known PSL={t}, every first-step site and second-layer paths.",flush=True)

def record(n,recipe,edits,metric,verify=exact):
    p,r,z=recipe
    x=start(n,recipe)
    check(len(set(edits))==len(edits) and all(0<=i<n for i in edits), "bad edit list")
    x[edits]*=-1
    peak,num,e,c=verify(x)
    check(peak*(1<<metric_bits(n))+num==int(metric), "host disagrees with GPU metric")
    return dict(n=n,psl=peak,energy=e,merit_factor=round(n*n/(2*e),10),
                normalized_db=round(20*math.log10(peak/n),6),
                peak_lags=[[int(k)+1,int(c[k])] for k in np.flatnonzero(abs(c)==peak)],
                origin="structured RTX pilot",construction=dict(prime=p,start=r,zero=z,flip_sites=sorted(edits)),
                ordered_sites=edits,hex=hexadecimal(x),
                canonical_sha256=hashlib.sha256(canonical(x).encode("ascii")).hexdigest())


def positive_control(engine):
    recipe=(1009,260,-1)
    w=32 if engine.profile in ("relaxed","four") else 16
    path,val=engine.run(start(1024,recipe)[None,:],22,11,w)
    h,_,j=map(int,np.unravel_index(val.argmin(),val.shape))
    d=record(1024,recipe,reconstruct(path,0,h,j),val[h,0,j])
    check(d["psl"]<=22, "raw 1024 positive control did not recover 22")
    print("Raw 1024 control reached",d["psl"],"energy",d["energy"],flush=True)
    return d


def control_8192(engine):
    recipe=(8111,1937,1)
    path,val=engine.run(start(8192,recipe)[None,:],64,90,32)
    h,_,j=map(int,np.unravel_index(val.argmin(),val.shape))
    d=record(8192,recipe,reconstruct(path,0,h,j,8192),val[h,0,j])
    check(d["psl"]<=65, "8192 control did not recover 65")
    print("Raw 8192 control reached",d["psl"],"energy",d["energy"],flush=True)
    return d


def control_16384(engine):
    recipe=(16361,4030,-1)
    path,val=engine.run(start(16384,recipe)[None,:],91,164,16)
    h,_,j=map(int,np.unravel_index(val.argmin(),val.shape))
    d=record(16384,recipe,reconstruct(path,0,h,j,16384),val[h,0,j])
    check((d["psl"],d["energy"])==(93,26520364), "16384 control changed")
    print("Raw 16384 control reached",d["psl"],"energy",d["energy"],flush=True)
    return d


def control_32768(engine):
    recipe=(32633,8100,-1)
    fine=engine.profile=="precise"
    path,val=engine.run(start(32768,recipe)[None,:],131 if fine else 132,328,16)
    h,_,j=map(int,np.unravel_index(val.argmin(),val.shape))
    d=record(32768,recipe,reconstruct(path,0,h,j,32768),val[h,0,j])
    expected=(132,107307100) if fine else (134,106446996)
    check((d["psl"],d["energy"])==expected, "32768 control changed")
    print("Raw 32768 control reached",d["psl"],"energy",d["energy"],flush=True)
    return d


def control_65536(engine):
    recipe=(65309,16387,-1)
    path,val=engine.run(start(65536,recipe)[None,:],187,656,16)
    # Seven precise-profile words tie at (188, 3). At T+1 the excess is
    # fixed by peak count, so the Rust control next minimizes exact energy.
    # This is a host-only check. The beam and hit filter are unchanged.
    tied=np.argwhere(val[:,0]==val[:,0].min())
    if engine.profile!="precise":
        tied=tied[:1]
    candidates=(record(65536,recipe,reconstruct(path,0,int(h),int(j),65536),
                       val[h,0,j],engine.verify) for h,j in tied)
    d=min(candidates,key=lambda r:r["energy"])
    expected=(188,3,428234272) if engine.profile=="precise" else (190,1,426651808)
    actual=d["psl"],len(d["peak_lags"]),d["energy"]
    check(actual==expected,f"65536 raw control changed, got {actual}, expected {expected}")
    print("Raw 65536 control reached",d["psl"],"energy",d["energy"],flush=True)
    return d


def rank_windows(n,p,t,phase_width=None):
    # Use the unrounded, hard-cap half-root price in 16-lag bands.
    # Omit a constant repeat peak only at screening time.
    k=np.arange(8,n,16)[:,None]
    m=n-k
    c=np.arange(bins(n))
    d=np.maximum(n-2*k,0)
    s=2*(m-d)
    pos=np.minimum(m,(m+c)/2)
    neg=m-pos
    a=pos*np.maximum(0,pos-1)/(m*(m-1))
    b=neg*np.maximum(0,neg-1)/(m*(m-1))
    law=np.array([d*a,s*pos/m,n-d-s+d*(1.-a-b),s*neg/m,d*b])/n
    v=np.broadcast_to((c<=t).astype(float),pos.shape)
    for _ in range(round(math.sqrt(n)/2)):
        v=sum(prob*v[:,np.minimum(bins(n)-1,abs(c+2*j-4))] for j,prob in enumerate(law))
    cost=-np.log(np.maximum(1.e-32,v))
    width=phase_width or {1024:90,2048:135,4096:170,8192:160,16384:224,32768:288,65536:384}[n]
    center=p//4+(p-n)//2
    if n==65536:
        # Slide each raw window by one. Only two products per lag change.
        first=center-width
        offsets=np.arange(n-1)//16*bins(n)
        scores=[]
        for z in (-1,1):
            x=start(n+2*width,(p,first,z)).astype(np.int32)
            ac=corr(x[:n])[1:].astype(np.int32)
            for j in range(2*width+1):
                if j:
                    ac-=x[j-1]*x[j:j+n-1]
                    ac+=x[j+n-1]*x[j+n-2:j-1:-1]
                a=abs(ac)
                if p<n:
                    a[p-1]=0
                price=cost.ravel()[offsets+np.minimum(a,bins(n)-1)].sum()
                scores.append((float(price),(p,first+j,z)))
        return [item for _,item in sorted(scores)]
    recipes=[(p,r,z) for r in range(center-width,center+width+1) for z in (-1,1)]
    entries=[]
    for first in range(0,len(recipes),64):
        group=recipes[first:first+64]
        ac=abs(corr(np.stack([start(n,row) for row in group]))[:,1:])
        if p<n:
            ac[:,p-1]=0
        score=cost[np.arange(n-1)//16,ac.clip(max=bins(n)-1)].sum(axis=1)
        entries.extend(zip(map(float,score),group))
    return [item for _,item in sorted(entries)]


def panels(n,t,top=0):
    # Keep both signs of a phase in one panel. Neighbouring rotations
    # remain correlated. Interleave periods so the first batch covers all.
    ranks={p:rank_windows(n,p,t) for p in PRIMES[n]}
    for d in DEPTHS[n]:
        active=[p for p in PRIMES[n] if n!=4096 or (p==4021)==(d==55)]
        for panel in (0,1):
            selected=[[v for v in ranks[p] if (v[1]//4)&1==panel] for p in active]
            rows=[s[i] for i in range(max(map(len,selected))) for s in selected if i<len(s)]
            yield d,panel,rows[:top] if top else rows


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n", encoding="ascii")


def append(path, obj):
    with path.open("a",encoding="ascii") as f:
        print(json.dumps(obj,separators=(",",":")), file=f)


def summary(stats):
    result=[]
    for (n,panel,w),q in sorted(stats.items()):
        total=q["elapsed"]
        hist=collections.Counter(q["pool"].values())
        rare=sum(v for k,v in hist.items() if k<=LIMIT[n])
        result.append(dict(n=n,panel=panel,width=w,starts=q["starts"],seconds=round(total,5),
                           best=q["best"],unique=len(q["pool"]),few=rare,
                           peaks_histogram=dict(sorted(hist.items())),few_limit=LIMIT[n],
                           unique_per_second=round(len(q["pool"])/total,5),
                           few_per_second=round(rare/total,5)))
    return result


def retained(val, bits, t, save_peaks):
    """Filter host replay at T+1. Every word meeting the target is eligible."""
    level=val>>bits
    near=level==t+1
    keep=near & ((val&((1<<bits)-1))<=save_peaks) if save_peaks else near
    return (level<=t)|keep,int(np.count_nonzero(near))


def attempt(eng, group, panel, width, d, t, forecast, folder, cache, save_peaks=0):
    begin=time.monotonic()
    x=np.stack([start(eng.n,r) for r in group])
    path,val=eng.run(x,t,d,width,forecast=forecast)
    kernel_plus_transfer=time.monotonic()-begin
    bits=metric_bits(eng.n)
    best=int(val.min())>>bits
    hits={}
    accept,visits=retained(val,bits,t,save_peaks)
    for h,b,j in np.argwhere(accept):
        h,b,j=int(h),int(b),int(j)
        edits=reconstruct(path,b,h,j,eng.n)
        y=x[b].copy()
        y[edits]*=-1
        key=canonical(y)
        metric=int(val[h,b,j])
        if key not in cache:
            obj=record(eng.n,group[b],edits,metric,eng.verify)
            if obj["psl"]<=t and eng.verify is not exact:
                check(obj==record(eng.n,group[b],edits,metric),"strict hit failed reference replay")
            obj.update(target=t,depth=d,width=width,panel=panel,forecast=forecast,profile=eng.profile)
            cache[key]=(metric,obj)
            append(folder/"hits.jsonl",obj)
            if obj["psl"]<=t:
                dump(folder/"strict.json",obj)
                print("STRICT HIT",eng.n,obj["psl"],"saved strict.json",flush=True)
                return None
        check(metric==cache[key][0],"inconsistent repeated result")
        hits[cache[key][1]["canonical_sha256"]]=metric&((1<<bits)-1)
    elapsed=time.monotonic()-begin
    return dict(n=eng.n,target=t,depth=d,width=width,panel=panel,forecast=forecast,profile=eng.profile,
                starts=group,best=best,seconds=elapsed,search_and_transfer=kernel_plus_transfer,
                near_visits=visits,hits=hits)


def pilot(engines,args,folder,started):
    stats={}
    overall=started+args.seconds
    schedule=((args.only,900),) if args.only in (8192,16384,32768,65536) else ((1024,480),(2048,180),(4096,120))
    for n,seconds in schedule:
        if args.only and n!=args.only:
            continue
        eng=engines[n]
        t=WITNESS[n][0]-1-int(eng.profile=="precise")
        stop=min(overall,time.monotonic()+(args.seconds if args.only else args.seconds*seconds/900))
        cache={}
        cases=list(panels(n,t,args.top))
        # At 8192 the CPU reference depth (90) is kept only for the raw control.
        if n==8192:
            cases=[c for c in cases if c[0]!=90]
        estimate=0.
        pairs=0
        # No duplicate deterministic jobs. Rotate depth, panel, phase rank
        # and forecast. Compare widths on identical starts, alternating order.
        jobs=[(a,b,r[i:i+args.batch]) for i in range(0,max(len(c[2]) for c in cases),args.batch)
              for a,b,r in cases if i<len(r)]
        for forecast in (100,75,125):
            for depth,panel,group in jobs:
                if time.monotonic()+max(0.25,estimate*1.2)>=stop:
                    break
                tic=time.monotonic()
                pair=[]
                for w in ((16,128) if (panel+pairs//2)%2==0 else (128,16)):
                    row=attempt(eng,group,panel,w,depth,t,forecast,folder,cache,args.save_peaks)
                    if row is None:
                        return summary(stats)
                    pair.append(row)
                    if time.monotonic()>=stop and len(pair)==1:
                        append(folder/"unpaired.jsonl",row)
                        break
                if len(pair)<2:
                    break
                pairs+=1
                for row in pair:
                    key=n,panel,row["width"]
                    q=stats.setdefault(key,dict(pool={},elapsed=0.,starts=0,best=n))
                    q["elapsed"]+=row["seconds"]
                    q["starts"]+=len(group)
                    q["pool"].update(row["hits"])
                    q["best"]=min(q["best"],row["best"])
                append(folder/"pairs.jsonl",pair)
                dump(folder/"summary.json",summary(stats))
                estimate=max(.8*estimate,time.monotonic()-tic)
                if pairs<=2 or pairs%10==0:
                    print("N",n,"paired batches",pairs,"verified unique",len(cache),
                          "remaining seconds",round(stop-time.monotonic(),1),flush=True)
            if time.monotonic()+max(0.25,estimate*1.2)>=stop:
                break
        print("Finished",n,"paired batches",pairs,flush=True)
    return summary(stats)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--cpu",action="store_true",help="emulate kernels natively using a local C++ compiler")
    p.add_argument("--native-check",action="store_true",help="compile the optional exact C++ host checks")
    p.add_argument("--smoke",action="store_true",help="run controls only")
    p.add_argument("--only",type=int,choices=tuple(PRIMES))
    p.add_argument("--profile",choices=("pilot","full","relaxed","four","precise"),default="pilot",
                   help="four and precise use four children. precise uses finer prices at h>=8 and a lower target")
    p.add_argument("--seconds",type=int,default=900,help="wall-clock budget including checks")
    p.add_argument("--batch",type=int,default=32,help="number of independent seeds per batch")
    p.add_argument("--top",type=int,default=0,help="keep the first K starts per panel and depth (0 = all)")
    p.add_argument("--save-peaks",type=int,default=0,help="limit peak count when saving T+1 only (0 = all)")
    args=p.parse_args()
    if args.save_peaks<0:
        p.error("expected a nonnegative peak count")
    if args.top<0:
        p.error("expected a nonnegative number of starts")
    if args.profile=="precise" and args.only not in (32768,65536):
        p.error("use --only 32768 or 65536 for --profile precise")
    if args.only in (8192,16384,32768,65536) and args.profile not in ("four","precise"):
        p.error("the longer lengths need --profile four or precise")
    if (args.only==65536 or args.profile=="precise") and args.batch>16:
        p.error("the staged pilot needs --batch 16 or smaller")
    if not 1<=args.batch<=256 or not 1<=args.seconds<=900:
        p.error("expected 1..256 for batch and 1..900 for seconds")
    folder=args.out
    folder.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    env=dict(mode="cpu" if args.cpu else "device", numpy=np.__version__,
             pilot_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             settings={a:b for a,b in vars(args).items() if a!="out"})
    if not args.cpu:
        import cupy as cp
        prop=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        sm=int(prop["major"])*10+int(prop["minor"])
        check(sm>=80,"requires an Ampere or newer GPU")
        env.update(device=str(prop["name"]),sm=sm,cupy=cp.__version__,
                   runtime=int(cp.cuda.runtime.runtimeGetVersion()))
    dump(folder/"environment.json",env)
    print(env,flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        verifier=native_verifier(Path(tmp)) if args.native_check else exact
        engines={}
        sizes=(1024,args.only) if args.only in (8192,16384,32768,65536) else (1024,2048,4096)
        for n in sizes:
            profile="four" if n==1024 and args.profile=="precise" else args.profile
            eng=Engine(n,args.cpu,Path(tmp),profile)
            if args.native_check:
                validate_native(verifier,n)
                eng.verify=verifier
            validate(eng)
            engines[n]=eng
        control=positive_control(engines[1024])
        dump(folder/"control.json",control)
        if args.only==8192:
            dump(folder/"control8192.json",control_8192(engines[8192]))
        if args.only==16384:
            dump(folder/"control16384.json",control_16384(engines[16384]))
        if args.only==32768:
            dump(folder/"control32768.json",control_32768(engines[32768]))
        if args.only==65536:
            dump(folder/"control65536.json",control_65536(engines[65536]))
        elapsed=time.monotonic()-started
        print("Control checks passed in",round(elapsed,2),"seconds",flush=True)
        if args.smoke:
            return
        check(elapsed<min(args.seconds,120),"control budget exhausted")
        data=pilot(engines,args,folder,started)
        dump(folder/"summary.json",data)
        print(json.dumps(data,indent=2))
        print("Elapsed",round(time.monotonic()-started,2),"seconds. Outputs in",folder,flush=True)


if __name__=="__main__":
    main()
