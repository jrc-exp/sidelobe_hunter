//! Exact Hamming-ball search around one binary sequence, for native AVX-512.
//! rustc --edition 2021 -C opt-level=3 -C target-cpu=native solvers/long_psl/cpu_saw_ball.rs -o ball
//! ball N target radius workers hex
//! Searches every shell 1..=radius until one contains a solution. The input
//! is checked first. Site zero is the most significant of the N valid bits.
//! For N=1024, --cfg quick_pivot --cfg incidence --cfg packed tries small
//! long-lag covers before coupled pruning with three changes remaining.
//! This is a local exclusion result only, never an unrestricted PSL bound.
use std::arch::x86_64::*;
use std::sync::{atomic::{AtomicUsize,Ordering},Mutex};
use std::time::Instant;

// --cfg long_ball admits the three large CPU pilots without enlarging
// frames in the shorter search. Positive lags are stored as signed bytes.
const W:usize=if cfg!(long_ball){4096}else{512};
const MAX_R:usize=12;
type Corr=[i8;W];
type Set=[u64;W/64];
#[cfg(incidence)]
#[path = "long_incidence.rs"]
mod incidence;
#[cfg(packed)]
#[path = "long_packed.rs"]
mod packed;
#[cfg(aggregate)]
#[path="long_sum.rs"]
mod sum_rule;
#[cfg(coupled)]
#[path="long_coupled.rs"]
mod coupled;

#[derive(Clone)]
struct State {
    n:usize,
    x:[i8;3*W], // +/-2 signs between zero pads
    reverse:[i8;2*W],
    negative:Set, // original sign is enough for every unselected site
    #[cfg(packed)]
    bits:packed::Bits,
}

fn direct(x:&[i8])->Vec<i32> {
    (1..x.len()).map(|k| x.iter().zip(&x[k..]).map(|(&a,&b)| (a*b) as i32).sum()).collect()
}

fn parse(n:usize,h:&str)->Vec<i8> {
    let digits:Vec<_>=h.trim_start_matches("0x").chars().rev().map(|v|v.to_digit(16).expect("invalid hex")).collect();
    assert!(!digits.is_empty());
    let bit=|i:usize|digits.get(i>>2).copied().unwrap_or(0)>>(i&3)&1;
    assert!((n..4*digits.len()).all(|j|bit(j)==0),"bits above N");
    (0..n).rev().map(|i|if bit(i)!=0 {1} else {-1}).collect()
}

fn encode(x:&[i8])->String {
    let mut digits=vec![0u32;x.len().div_ceil(4)];
    for (i,&a) in x.iter().rev().enumerate() {
        if a>0 {digits[i>>2]|=1<<(i&3);}
    }
    digits.iter().rev().map(|&v|char::from_digit(v,16).unwrap()).collect()
}

#[derive(Default,Clone)]
struct Stats {
    nodes:[u64;MAX_R+1],
    impossible:[u64;MAX_R+1],
    sparse:[u64;MAX_R+1],
    hits:u64,
    solution:Option<Vec<i8>>,
    #[cfg(catalog)]
    all:Vec<Vec<i8>>,
}

impl Stats {
    fn merge(&mut self,other:Self) {
        for i in 0..=MAX_R {
            self.nodes[i]+=other.nodes[i];
            self.impossible[i]+=other.impossible[i];
            self.sparse[i]+=other.sparse[i];
        }
        self.hits+=other.hits;
        #[cfg(catalog)]
        self.all.extend(other.all);
        if self.solution.is_none() {self.solution=other.solution;}
    }
}

impl State {
    fn new(seq:&[i8],r:usize)->(Self,Corr) {
        let n=seq.len();
        assert!((2..=W).contains(&n) && r<=MAX_R);
        let s=Self::from_signs(seq);
        let mut c=[0i8;W];
        for (j,v) in direct(seq).into_iter().enumerate() {
            assert!(v.abs()+4*r as i32<=127,"i8 headroom needed");
            c[j]=v as i8;
        }
        (s,c)
    }

    fn from_signs(seq:&[i8])->Self {
        let n=seq.len();
        assert!((2..=W).contains(&n));
        let mut s=Self{n,x:[0;3*W],reverse:[0;2*W],negative:[0;W/64],
            #[cfg(packed)] bits:packed::Bits::new()};
        for (i,&a) in seq.iter().enumerate() {
            assert!(a.abs()==1);
            s.x[W+i]=2*a;
            s.reverse[n-i-1]=2*a;
            s.negative[i/64]|=((a<0) as u64)<<(i%64);
        }
        #[cfg(packed)]
        s.bits.init(n,&s.negative);
        s
    }

    #[inline(always)]
    fn toggle(&mut self,i:usize) {
        self.x[W+i]*=-1;
        self.reverse[self.n-1-i]*=-1;
        #[cfg(packed)]
        self.bits.toggle(i);
    }

    #[inline(always)]
    unsafe fn child<const B:usize>(&self,i:usize,c:&Corr,next:&mut Corr) {
        let neg=0u64.wrapping_sub((self.x[W+i]>0) as u64);
        for b in 0..B {
            let read=|p:*const i8|_mm512_loadu_si512(p.add(64*b).cast());
            let f=read(self.x.as_ptr().add(W+i+1));
            let r=read(self.reverse.as_ptr().add(self.n-i));
            let v=_mm512_add_epi8(f,r);
            let d=_mm512_mask_sub_epi8(v,neg,_mm512_setzero_si512(),v);
            let y=_mm512_add_epi8(read(c.as_ptr()),d);
            _mm512_storeu_si512(next.as_mut_ptr().add(64*b).cast(),y);
        }
    }

    #[inline(always)]
    unsafe fn leaf<const B:usize>(&self,i:usize,c:&Corr,t:i32)->bool {
        let neg=0u64.wrapping_sub((self.x[W+i]>0) as u64);
        for b in 0..B {
            let read=|p:*const i8|_mm512_loadu_si512(p.add(64*b).cast());
            let v=_mm512_add_epi8(read(self.x.as_ptr().add(W+i+1)),read(self.reverse.as_ptr().add(self.n-i)));
            let d=_mm512_mask_sub_epi8(v,neg,_mm512_setzero_si512(),v);
            let y=_mm512_abs_epi8(_mm512_add_epi8(read(c.as_ptr()),d));
            if _mm512_cmpgt_epu8_mask(y,_mm512_set1_epi8(t as i8))!=0 {return false;}
        }
        true
    }

    // Flips commute. If m sites form a solution, each could be chosen
    // first. Therefore every one must leave |C[k]| <= T+(m-1)*U[k]
    // for every k. All their descendants also inherit the intersection.
    #[inline(always)]
    unsafe fn trim<const B:usize>(&self,c:&Corr,live:&mut Set,t:i32,m:i32,stats:&mut Stats)->bool {
        let mut active=[[0u64;W/64];2];
        let short=(self.n-1)/2;
        for b in 0..B {
            let a=_mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(64*b).cast()));
            let inside=prefix(short.saturating_sub(64*b).min(64));
            let bound=|r:i32|_mm512_mask_blend_epi8(inside,_mm512_set1_epi8((t+2*r) as i8),_mm512_set1_epi8((t+4*r) as i8));
            if _mm512_cmpgt_epu8_mask(a,bound(m))!=0 {
                stats.impossible[m as usize]+=1;
                return false;
            }
            let all=_mm512_cmpgt_epu8_mask(a,bound((m-2).max(0)));
            let strong=if cfg!(urgent) {_mm512_cmpgt_epu8_mask(a,bound(m-1))} else {all};
            active[0][b]=strong;
            active[1][b]=all&!strong;
        }
        for phase in 0..=usize::from(cfg!(urgent)) {
        for b in (0..B).rev() {
            let mut bits=active[phase][b];
            while bits!=0 {
                let j=63-bits.leading_zeros() as usize;
                bits^=1u64<<j;
                let k=1+64*b+j;
                let a=c[k-1] as i32;
                let u=if k<=short {4} else {2};
                let sign=0u64.wrapping_sub((a<0) as u64);
                let theta=a.abs()-t-u*(m-1);
                #[cfg(packed)]
                if B%8==0 {
                    let count=self.intersect::<B>(live,k,sign,theta);
                    if count<m {
                        stats.sparse[m as usize]+=1;
                        return false;
                    }
                    if m==1 && count<=3 {return true;}
                    continue;
                }
                let threshold=_mm512_set1_epi8(theta as i8);
                let mut count=0;
                for q in 0..B {
                    let p=self.x.as_ptr().add(W+64*q);
                    let l=_mm512_loadu_si512(p.sub(k).cast());
                    let r=_mm512_loadu_si512(p.add(k).cast());
                    let v=_mm512_add_epi8(l,r);
                    let y=_mm512_mask_sub_epi8(v,sign^self.negative[q],_mm512_setzero_si512(),v);
                    live[q]&=_mm512_cmpge_epi8_mask(y,threshold);
                    count+=live[q].count_ones() as i32;
                }
                if count<m {
                    stats.sparse[m as usize]+=1;
                    return false;
                }
                if m==1 && count<=3 {return true;}
            }
        }
        }
        true
    }

    // An illegal long lag consists of disjoint edges. At least one
    // incident endpoint of a product agreeing with C must be selected.
    // Use that endpoint as a pivot but keep other sites in descendants.
    #[inline(always)]
    unsafe fn cover<const B:usize>(&self,c:&Corr,live:Set,t:i32)->Set {
        for b in (0..B).rev() {
            let a=_mm512_abs_epi8(_mm512_loadu_si512(c.as_ptr().add(b*64).cast()));
            let bad=_mm512_cmpgt_epu8_mask(a,_mm512_set1_epi8(t as i8));
            if bad==0 {continue;}
            let k=b*64+64-bad.leading_zeros() as usize;
            if 2*k<self.n {break;}
            let sign=0u64.wrapping_sub((c[k-1]<0) as u64);
            let mut out=live;
            #[cfg(packed)]
            if B%8==0 {
                self.intersect::<B>(&mut out,k,sign,1);
                return out;
            }
            for q in 0..B {
                let p=self.x.as_ptr().add(W+64*q);
                let l=_mm512_loadu_si512(p.sub(k).cast());
                let r=_mm512_loadu_si512(p.add(k).cast());
                let v=_mm512_add_epi8(l,r);
                let y=_mm512_mask_sub_epi8(v,sign^self.negative[q],_mm512_setzero_si512(),v);
                out[q]&=_mm512_cmpgt_epi8_mask(y,_mm512_setzero_si512());
            }
            return out;
        }
        live
    }

    #[inline(never)]
    unsafe fn search<const B:usize>(&mut self,c:&Corr,mut live:Set,t:i32,m:usize,stats:&mut Stats) {
        stats.nodes[m]+=1;
        if !self.trim::<B>(c,&mut live,t,m as i32,stats) {return;}
        #[cfg(all(quick_pivot,incidence,packed))]
        let early=if m==3 && B==16 && self.n==1024 {
            self.last_three::<B>(c,live,t)
        } else {None};
        #[cfg(not(all(quick_pivot,incidence,packed)))]
        let early:Option<Set>=None;
        #[cfg(coupled)]
        if early.is_none() && m>=3 && !self.coupled_trim::<B>(c,t,m,&mut live) {return;}
        let mut left=live[..B].iter().map(|a|a.count_ones() as usize).sum::<usize>();
        #[cfg(incidence)]
        let mut choices=if let Some(a)=early {a} else if m>1 {self.incidence::<B>(c,live,t,m)} else {live};
        #[cfg(not(incidence))]
        let mut choices=if cfg!(cover) && m>1 {self.cover::<B>(c,live,t)} else {live};
        #[cfg(aggregate)]
        if early.is_none() && m>=2 {choices=self.aggregate::<B>(c,live,choices,t,m);}
        let mut next=[0i8;W];
        for b in 0..B {
            while choices[b]!=0 && left>=m {
                let bit=choices[b].trailing_zeros() as usize;
                let i=64*b+bit;
                choices[b]&=choices[b]-1;
                live[b]&=!(1u64<<bit);
                left-=1;
                if m==1 {
                    stats.nodes[0]+=1;
                    if self.leaf::<B>(i,c,t) {
                        self.toggle(i);
                        let x:Vec<i8>=self.x[W..W+self.n].iter().map(|a|a/2).collect();
                        assert!(direct(&x).iter().all(|z|z.abs()<=t));
                        #[cfg(list_hits)]
                        println!("ball_hit,{}",encode(&x));
                        stats.hits+=1;
                        #[cfg(catalog)]
                        stats.all.push(x.clone());
                        if stats.solution.is_none() {stats.solution=Some(x);}
                        self.toggle(i);
                    }
                } else {
                    self.child::<B>(i,c,&mut next);
                    self.toggle(i);
                    self.search::<B>(&next,live,t,m-1,stats);
                    self.toggle(i);
                }
            }
        }
    }
}

fn prefix(n:usize)->u64 {
    if n==64 {u64::MAX} else {(1u64<<n)-1}
}

fn shell<const B:usize>(s:&State,c:&Corr,t:i32,r:usize,workers:usize)->Stats {
    assert!(r>0 && r<=MAX_R && t>=1 && t<=50 && s.n<=64*B && B<=W/64 && workers>0);
    let mut live=[0u64;W/64];
    for i in 0..s.n {live[i/64]|=1u64<<(i%64);}
    let mut stats=Stats::default();
    if r==1 {
        unsafe {s.clone().search::<B>(c,live,t,1,&mut stats);}
        return stats;
    }
    stats.nodes[r]=1;
    if !unsafe {s.trim::<B>(c,&mut live,t,r as i32,&mut stats)} {return stats;}
    // Branch on a necessary cover at the root too. Only previous COVER
    // members can be deleted here. Uncovered earlier bits remain legal.
    let choices=if cfg!(cover) {unsafe{s.cover::<B>(c,live,t)}} else {live};
    let next=AtomicUsize::new(0);
    let total=Mutex::new(stats);
    std::thread::scope(|scope|{
        for _ in 0..workers {
            scope.spawn(||{
                let mut s=s.clone();
                let mut local=Stats::default();
                let mut child=[0;W];
                loop {
                    let i=next.fetch_add(1,Ordering::Relaxed);
                    if i>=s.n {break;}
                    if (choices[i/64]>>(i&63))&1==0 {continue;}
                    let mut subset=live;
                    for b in 0..i/64 {subset[b]&=!choices[b];}
                    subset[i/64]&=!(choices[i/64]&prefix(1+i%64));
                    unsafe {s.child::<B>(i,c,&mut child);}
                    s.toggle(i);
                    unsafe {s.search::<B>(&child,subset,t,r-1,&mut local);}
                    s.toggle(i);
                }
                total.lock().unwrap().merge(local);
            });
        }
    });
    total.into_inner().unwrap()
}

#[path = "saw_basin.rs"]
mod basin;
#[cfg(any(long_ball, short_windows))]
#[path = "long_windows.rs"]
pub(crate) mod windows;

fn main() {
    let args:Vec<_>=std::env::args().collect();
    if args.get(1).map(String::as_str)==Some("basin") {return basin::main(&args);}
    #[cfg(any(long_ball, short_windows))]
    if args.get(1).map(String::as_str)==Some("windows") {return windows::main(&args);}
    #[cfg(all(any(long_ball, short_windows),catalog))]
    if args.get(1).map(String::as_str)==Some("catalog") {return windows::main(&args);}
    assert_eq!(args.len(),6,"N T radius threads hex");
    assert!(is_x86_feature_detected!("avx512bw"));
    let n=args[1].parse().unwrap();
    let t=args[2].parse().unwrap();
    let r=args[3].parse().unwrap();
    let workers=args[4].parse().unwrap();
    assert!(r>0 && r<=n && n<=W);
    let x=parse(n,&args[5]);
    let (s,c)=State::new(&x,r);
    let start=Instant::now();
    if direct(&x).iter().all(|v|v.abs()<=t) {
        println!("input already valid {}",encode(&x));return;
    }
    let mut combinations=1u128;
    for d in 1..=r {
        combinations=combinations*(n-d+1) as u128/d as u128;
        let timer=Instant::now();
        let stats=match n {
            0..=128=>shell::<2>(&s,&c,t,d,workers),
            129..=256=>shell::<4>(&s,&c,t,d,workers),
            257..=384=>shell::<6>(&s,&c,t,d,workers),
            385..=512=>shell::<8>(&s,&c,t,d,workers),
            #[cfg(long_ball)]
            513..=1024=>shell::<16>(&s,&c,t,d,workers),
            #[cfg(long_ball)]
            1025..=2048=>shell::<32>(&s,&c,t,d,workers),
            #[cfg(long_ball)]
            2049..=4096=>shell::<64>(&s,&c,t,d,workers),
            _=>unreachable!(),
        };
        println!("N={n} d={d} size={combinations} hits={} nodes[leaves..root]={:?} cap_prunes={:?} mask_prunes={:?} {:.4}s total={:.4}s",
            stats.hits,&stats.nodes[..=d],&stats.impossible[..=d],&stats.sparse[..=d],
            timer.elapsed().as_secs_f64(),start.elapsed().as_secs_f64());
        if let Some(y)=stats.solution {
            assert_eq!(y.iter().zip(&x).filter(|(a,b)|a!=b).count(),d);
            println!("N={n} target={t} distance={d} solution={}",encode(&y));break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compare_every_combination() {
        let mut seed=782211u64;
        for n in [5,7,9,11,14,16] {
            for _ in 0..6 {
                let x:Vec<_>=(0..n).map(|_| {
                    seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if seed>>63==0 {1} else {-1}
                }).collect();
                assert_eq!(parse(n,&encode(&x)),x);
                let (s,c)=State::new(&x,4);
                let mut truth=[[0u64;8];5];
                for mask in 1u32..1<<n {
                    let r=mask.count_ones() as usize;
                    if r>4 {continue;}
                    let mut y=x.clone();
                    for i in 0..n {if mask>>i&1!=0 {y[i]=-y[i];}}
                    let psl=direct(&y).iter().map(|v|v.abs()).max().unwrap();
                    for t in psl..=7 {truth[r][t as usize]+=1;}
                }
                for r in 1..=4 {
                    for t in 1..=7 {
                        let a=shell::<2>(&s,&c,t,r,2);
                        assert_eq!(a.hits,truth[r][t as usize],"n={n} t={t} r={r}");
                    }
                }
            }
        }
    }
    #[test]
    fn long_pairs_and_padded_vectors() {
        let mut seed=989215163u64;
        for n in [63,64,65,114,128,169,200,255,256,257,288,384,512] {
            let x:Vec<_>=(0..n).map(|_| {
                seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;
                if seed&1==0 {1} else {-1}
            }).collect();
            let (mut s,c)=State::new(&x,2);
            let t=direct(&x).iter().map(|a|a.abs()).max().unwrap().clamp(4,50)-2;
            let mut count=0;
            let mut c1=[0;W];
            for i in 0..n {
                unsafe {s.child::<8>(i,&c,&mut c1);}
                s.toggle(i);
                let mut y=x.clone();y[i]*=-1;
                for (k,v) in direct(&y).into_iter().enumerate() {assert_eq!(c1[k] as i32,v);}
                for j in i+1..n {count+=unsafe {s.leaf::<8>(j,&c1,t)} as u64;}
                s.toggle(i);
            }
            assert_eq!(shell::<8>(&s,&c,t,2,3).hits,count);
        }
    }
}
