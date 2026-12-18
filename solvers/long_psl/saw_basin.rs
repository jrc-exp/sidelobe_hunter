//! Single-flip sublevel connectivity for the same anchors as cpu_saw_ball.
//! T=0 uses energy. T>0 uses the parity-rounded violation V from the PSL walk.
//! A run is complete only if the heap drains. Fixed-width XOR keys are compared
//! in full, including on hash collisions.
use super::*;
use std::collections::{HashSet,BinaryHeap};
use std::cmp::Reverse;

fn score(c:&[i32],t:i32)->i32 {
    c.iter().map(|&z| if t==0 {z*z} else {(z.abs()+((z^t)&1)-t).max(0)}).sum()
}

#[inline(always)]
unsafe fn prices<const B:usize,const ENERGY:bool>(s:&State,c:&Corr,limit:__m512i,out:&mut [i32;W]) {
    for i in 0..s.n {
        let neg=0u64.wrapping_sub((s.x[W+i]>0) as u64);
        let mut total=_mm512_setzero_si512();
        for b in 0..B {
            let read=|p:*const i8|_mm512_loadu_si512(p.add(64*b).cast());
            let v=_mm512_add_epi8(read(s.x.as_ptr().add(W+i+1)),read(s.reverse.as_ptr().add(s.n-i)));
            let d=_mm512_mask_sub_epi8(v,neg,_mm512_setzero_si512(),v);
            let a=_mm512_abs_epi8(_mm512_add_epi8(read(c.as_ptr()),d));
            total=if ENERGY {_mm512_dpbusd_epi32(total,a,a)}
                else {_mm512_dpbusd_epi32(total,_mm512_subs_epu8(a,limit),_mm512_set1_epi8(1))};
        }
        out[i]=_mm512_reduce_add_epi32(total);
    }
}

struct Node {
    key:Set,
    parent:usize,
    site:usize,
    cost:i32
}

fn bits(key:Set)->usize { key.iter().map(|a|a.count_ones() as usize).sum() }

fn show(nodes:&[Node],id:usize,reason:&str,root:&[i8],t:i32,saddle:i32,count:usize) {
    let mut path=Vec::new();
    let mut idx=id;
    while idx!=0 {
        path.push((nodes[idx].site,nodes[idx].cost));
        idx=nodes[idx].parent;
    }
    path.reverse();
    let mut x=root.to_vec();
    for &(site,cost) in &path {
        x[site]*=-1;
        assert_eq!(score(&direct(&x),t),cost);
    }
    let c=direct(&x);
    assert_eq!(nodes[id].cost,score(&c,t));
    let e:i32=c.iter().map(|v|v*v).sum();
    let p=c.iter().map(|v|v.abs()).max().unwrap();
    println!("{reason} expanded={count} cost={} barrier={saddle} d={} E={e} PSL={p} path={path:?} hex={}",nodes[id].cost,bits(nodes[id].key),encode(&x));
}

#[derive(Debug,Default)]
struct Report {
    done:bool, count:usize, minima:usize, max_d:usize, next:i32, best:i32, first:i32
}

// Prim's expansion with vertex weights. The maximum cost of the vertices
// removed thus far is the least possible ceiling for a path to this vertex.
// Every cheaper connected vertex must come out before that maximum can rise.
fn run<const B:usize>(root:&[i8],t:i32,ceiling:i32,budget:usize,verbose:bool)->Report {
    let n=root.len();
    assert!((0..=60).contains(&t)&&budget>0&&n<=B*64&&B<=W/64);
    let initial=score(&direct(root),t);
    assert!(initial<=ceiling,"anchor score {initial} exceeds ceiling {ceiling}");
    let (mut s,mut c)=State::new(root,1);
    let caps:[i8;64]=std::array::from_fn(|i|(t-((t^(n as i32-1-i as i32))&1)) as i8);
    let limit=unsafe{_mm512_loadu_si512(caps.as_ptr().cast())};
    let mut cost=[0;W];
    let mut old=[0;W/64];
    let mut nodes=vec![Node{key:old,parent:0,site:0,cost:initial}];
    let mut queue=BinaryHeap::from([Reverse((initial,0usize))]);
    let mut known=HashSet::from([old]);
    let mut saddle=initial;
    let mut report=Report{best:initial,first:-1,next:i32::MAX,..Report::default()};
    'flood:while let Some(Reverse((here,id)))=queue.pop(){
        let key=nodes[id].key;
        saddle=saddle.max(here);
        report.count+=1;
        let dist=bits(key);
        report.max_d=dist.max(report.max_d);
        // Intermediate C values may wrap modulo 256 along this shortcut.
        // The final values are exact because a queued state's actual parent
        // has |C| <= 123 and one edge changes any lag by at most 4.
        for b in 0..B {
            let mut mask=key[b]^old[b];
            while mask!=0 {
                let j=64*b+mask.trailing_zeros() as usize;
                let mut child=[0;W];
                unsafe{s.child::<B>(j,&c,&mut child);}
                s.toggle(j);
                c=child;
                mask&=mask-1;
            }
        }
        old=key;
        assert!(c[..n].iter().all(|&a|a.unsigned_abs()<=123),"need wider C at this ceiling");
        unsafe{
            if t==0 {prices::<B,true>(&s,&c,limit,&mut cost);}
            else {prices::<B,false>(&s,&c,limit,&mut cost);}
        }
        let lowest=*cost[..n].iter().min().unwrap();
        if here<report.best {
            report.best=here;
            if verbose{show(&nodes,id,"improved",root,t,saddle,report.count);}
        }
        if id>0 && lowest>here {
            report.minima+=1;
            if report.first<0{report.first=saddle;}
            if verbose && report.minima<=3{show(&nodes,id,"strict",root,t,saddle,report.count);}
        }
        for j in 0..n {
            let v=cost[j];
            if v>ceiling {report.next=report.next.min(v);continue;}
            let mut flipped=key;
            flipped[j/64]^=1u64<<(j%64);
            if known.insert(flipped) {
                if nodes.len()>=budget {break 'flood;}
                queue.push(Reverse((v,nodes.len())));
                nodes.push(Node{key:flipped,site:j,parent:id,cost:v});
            }
        }
    }
    report.done=nodes.len()==report.count && known.len()==report.count;
    report
}

pub(super) fn main(args:&[String]) {
    assert_eq!(args.len(),7,"basin N T ceiling max_states hex");
    assert!(is_x86_feature_detected!("avx512bw")&&is_x86_feature_detected!("avx512vnni"));
    let n=args[2].parse().unwrap();
    let t=args[3].parse().unwrap();
    let ceiling=args[4].parse().unwrap();
    let budget=args[5].parse().unwrap();
    let x=parse(n,&args[6]);
    let start=Instant::now();
    let initial=score(&direct(&x),t);
    let report=match n {
        0..=128=>run::<2>(&x,t,ceiling,budget,true),
        129..=256=>run::<4>(&x,t,ceiling,budget,true),
        257..=384=>run::<6>(&x,t,ceiling,budget,true),
        385..=512=>run::<8>(&x,t,ceiling,budget,true),
        #[cfg(long_ball)]
        513..=1024=>run::<16>(&x,t,ceiling,budget,true),
        #[cfg(long_ball)]
        1025..=2048=>run::<32>(&x,t,ceiling,budget,true),
        #[cfg(long_ball)]
        2049..=4096=>run::<64>(&x,t,ceiling,budget,true),
        _=>panic!("invalid sequence length for this build"),
    };
    println!("N={n} t={t} start={initial} ceiling={ceiling} {report:?} {:.5}s",start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn brute_threshold_components(){
        let n=10;
        let x=parse(n,"16d");
        for t in [0,1,2,3] {
            let costs:Vec<_>=(0..1usize<<n).map(|m|{
                let mut y=x.clone();
                for i in 0..n { if m>>i&1==1 {y[i]*=-1;} }
                score(&direct(&y),t)
            }).collect();
            let mut first=-1;
            for plus in (0..=80).step_by(2) {
                let h=costs[0]+plus;
                let mut queue=vec![0usize];
                let mut seen=HashSet::from([0usize]);
                let mut count=0;
                let mut next=i32::MAX;
                while let Some(a)=queue.pop(){
                    let mut low=i32::MAX;
                    for b in 0..n {
                        let child=a^(1<<b);
                        low=low.min(costs[child]);
                        if costs[child]>h {next=next.min(costs[child]);}
                        else if seen.insert(child) {queue.push(child);}
                    }
                    if a!=0 && low>costs[a] {count+=1;}
                }
                if count>0 && first<0 {first=h;}
                let r=run::<2>(&x,t,h,1<<n,false);
                assert!(r.done);
                assert_eq!((r.count,r.minima,r.first,r.next),(seen.len(),count,first,next));
                assert_eq!(r.max_d,seen.iter().map(|m|m.count_ones() as usize).max().unwrap());
                assert_eq!(r.best,seen.iter().map(|&m|costs[m]).min().unwrap());
            }
            assert!(!run::<2>(&x,t,i32::MAX,5,false).done);
        }
    }
}
