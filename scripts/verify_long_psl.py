"""Export or verify exact long PSL results, independently of the Rust search.

The JSON contains the full MSB-first hexadecimal sequence and also the
Legendre recipe. Both sign encodings and all nonzero lags are cross-checked.
A reference extension, if selected, is annotated as such. No record claims.
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from functools import lru_cache
from math import isqrt, log10
from pathlib import Path

from verify_sequence import autocorr, bits_to_hex, hex_to_bits


def construct(n,p,r,zero):
    if p<3 or any(p%i==0 for i in range(2,isqrt(p)+1)) or zero not in (-1,1):
        raise ValueError("bad prime or sign")
    # Euler's criterion, independent of the generator's squares sieve.
    def leg(k):
        return zero if not k else 1 if pow(k,(p-1)//2,p)==1 else -1
    return [leg((r+j)%p) for j in range(n)]


def integer_lags(x):
    """Exact signed autocorrelation using carry-free decimal convolution.

    Encode each sign a as a+1, so every product lies in [0,4]. Each
    coefficient fits in one decimal block of width len(str(4*N)).
    Subtract the two linear sums and the overlap length to undo the bias.
    """
    from decimal import Decimal, Inexact, localcontext
    n=len(x)
    w=len(str(4*n))
    if any(z not in (-1,1) for z in x):
        raise ValueError("expected a binary sign sequence")
    digit={-1:'0'*w, 1:'0'*(w-1)+'2'}
    length=(2*n-1)*w
    with localcontext() as ctx:
        ctx.prec=length
        ctx.Emax=max(ctx.Emax,length+1)
        ctx.traps[Inexact]=True
        a=Decimal(''.join(map(digit.__getitem__,x)))
        b=Decimal(''.join(map(digit.__getitem__,reversed(x))))
        raw=format(a*b,'f').zfill(length)
    if len(raw)!=length:
        raise ValueError("incorrect packed product length")
    u=v=sum(x)
    if int(raw[(n-1)*w:n*w])-u-v-n!=n:
        raise ValueError("zero lag mismatch")
    out=[]
    for k in range(1,n):
        u-=x[n-k]
        v-=x[k-1]
        i=(n-1+k)*w
        out.append(int(raw[i:i+w])-u-v-(n-k))
    return out


def xor_lags(b,n):
    """Count disagreements without retaining zero padding above the overlap."""
    out=[]
    # Optional native helper. The portable implementation remains the default.
    helper=os.environ.get("LONG_PSL_XOR")
    if helper:
        from array import array
        from sys import byteorder
        word=format(b, f"0{(n+3)//4}x").encode("ascii")
        proc=subprocess.run([str(Path(helper).resolve(strict=True)),str(n)],input=word,
                            stdout=subprocess.PIPE,check=True)
        out=array('i')
        if out.itemsize!=4 or len(proc.stdout)!=4*(n-1):
            raise ValueError("expected one signed little-endian i32 per lag")
        out.frombytes(proc.stdout)
        if byteorder!="little":
            out.byteswap()
        return out.tolist()
    # Shifted b has k high zeros. Those positions contribute only the
    # number of ones in the original k-bit prefix to the unmasked XOR.
    prefix=0
    for k,d in enumerate(format(b,f"0{n}b")[:-1],1):
        prefix+=d=='1'
        out.append(n-k-2*((b^(b>>k)).bit_count()-prefix))
    return out


def encode_long(x):
    if len(x)<=65664:
        return bits_to_hex(x)
    return format(int(''.join('1' if y>0 else '0' for y in x),2), f"0{(len(x)+3)//4}x")


@lru_cache(maxsize=64)
def evaluate(h,n):
    supported = n in (999999,1000000,1000001) or any(n == m or (n % 2 == 1 and abs(n-m) < 128) for m in (1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576))
    if not supported or len(h)!=(n+3)//4 or any(c not in "0123456789abcdef" for c in h):
        raise ValueError("unexpected input")
    if n>65664:
        binary=format(int(h,16),f"0{n}b")
        if len(binary)!=n:
            raise ValueError("nonzero leading padding")
        x=[1 if d=='1' else -1 for d in binary]
    else:
        x=hex_to_bits(h,n)
    if encode_long(x)!=h:
        raise ValueError("hex encoding mismatch")
    b=int(h,16)
    # Use an exact carry-free product at large lengths. The XOR check
    # below remains independent of both this method and the Rust NTT.
    if n>65664:
        c=integer_lags(x)
    elif n>16512:
        try:
            import numpy as np
        except ImportError:
            c=autocorr(x)
        else:
            y=np.asarray(x,dtype=np.int32)
            c=np.correlate(y,y,'full')[n:].tolist()
    else:
        c=autocorr(x)
    other=xor_lags(b,n) if n>65664 else [
        n-k-2*((b^(b>>k))&((1<<(n-k))-1)).bit_count() for k in range(1,n)
    ]
    if c!=other:
        raise ValueError("correlations disagree")
    p=max(map(abs,c))
    e=sum(a*a for a in c)
    return x,dict(psl=p,energy=e,merit_factor=round(n*n/(2*e),10),
                  normalized_db=round(20*log10(p/n),6),
                  peak_lags=[[k,a] for k,a in enumerate(c,1) if abs(a)==p])


def verify(d):
    n=d["n"]
    x,stats=evaluate(d["hex"],n)
    if not all(d[k]==v for k,v in stats.items()):
        raise ValueError("wrong metrics or peak lags")
    r=d["construction"]
    a=construct(n,r["prime"],r["start"],r["zero"])
    if [i for i,(u,v) in enumerate(zip(x,a)) if u!=v]!=r["flip_sites"]:
        raise ValueError("the listed sign edits do not produce the sequence")
    if "beam_replay" in d:
        b=d["beam_replay"]
        raw=start(n,b["start"])
        diff=[i for i,(u,v) in enumerate(zip(x,raw)) if u!=v]
        if sorted(b["ordered_sites"])!=diff or len(diff)!=int(b["step"]):
            raise ValueError("deterministic beam recipe mismatch")
    beam_edits = f" beam flips {len(b['ordered_sites'])}" if "beam_replay" in d else ""
    print(n,stats["psl"],stats["energy"],stats["merit_factor"],
          "peaks",len(stats["peak_lags"]),"construction flips",len(r["flip_sites"]),
          d["origin"] + beam_edits)


def start(n,tag):
    if tag[0]=="b":
        from long_psl_seeds import reference
        prev=reference(n-1).tolist()
        where=tag.split("_")[1]
        z=int(where[1:])
        return [z]+prev if where.startswith("L") else prev+[z]
    if tag[0] not in "pq":
        raise ValueError(f"unsupported starting construction {tag!r}")
    raw=construct(n,*map(int,tag.split("~")[0][1:].split("_")))
    if "~" in tag:
        for i in map(int,tag.split("~")[1].split(".")):
            if not 0<=i<n:
                raise ValueError("edit outside sequence")
            raw[i]*=-1
    return raw


def search_rows(stream):
    """A million-sign row carries 250,000 hex characters in one field."""
    old=csv.field_size_limit()
    try:
        csv.field_size_limit(max(old,1 << 20))
        yield from csv.DictReader(stream)
    finally:
        csv.field_size_limit(old)


def replay_sweeps(s,n):
    """Convert the recorded candidate count into the native input budget."""
    visits, remainder=divmod(int(s["tests"]),n)
    fields=s["mode"].split("_")
    if len(fields)<2 or fields[1] not in {"374","375","377"}:
        return visits
    if fields[0]!="4224" or remainder or visits<1:
        raise ValueError("invalid variable-width budget")
    power=int(fields[1])

    def count(depth):
        parents=1
        total=0
        for j in range(depth):
            total+=parents
            if power==377:
                width=16<<(4*j//depth)
            elif power==374:
                width=8 if 4*j<depth else 128
            else:
                width=16 if 2*j<depth else 128
            parents=min(width,2*parents) if j else width
        return total

    # In a run one layer longer, width at j+1 is at least the old
    # width at j. This holds through the doubling cap as well.
    lo,hi=1,min(visits,11776)
    while lo<hi:
        d=(lo+hi)//2
        if count(d)<visits:
            lo=d+1
        else:
            hi=d
    if count(lo)!=visits:
        raise ValueError("parent count does not match a variable-width run")
    return 1+128*(lo-1)


def replay(d,exe,beam=False):
    """Replay a descent or exact-window result on a single CPU thread."""
    n=d["n"]
    s=d["beam_replay" if beam else "search"]
    tag=s["start"]
    raw=start(n,tag)
    with tempfile.TemporaryDirectory() as tmp:
        inp=Path(tmp)/"start.txt"
        out=Path(tmp)/"run.csv"
        inp.write_text(f"{tag} {encode_long(raw)}\n",encoding="ascii")
        if s["mode"].startswith("windows"):
            radius,shift=s["mode"][7:].split("_")
            parts=["windows",n,s["target"],radius,shift,1]
        else:
            parts=[n,s["target"],replay_sweeps(s,n),1,1,s["seed"],s["mode"]]
        # Every hit can print a complete million-sign word. Keep only the
        # final trace. Let errors reach stderr without waiting for the run.
        cmd=[str(exe.resolve()),*map(str,parts),str(inp),str(out)]
        trace=None
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as proc:
            for line in proc.stdout:
                if beam and line.startswith("beam_trace,"):
                    trace=line
            status=proc.wait()
            if status:
                raise subprocess.CalledProcessError(status,cmd)
        if beam and trace:
            order=json.loads(trace[trace.index("["):])
            if order!=s["ordered_sites"]:
                raise ValueError("beam trace did not reproduce the edit order")
        with out.open(encoding="ascii") as f:
            rows=list(search_rows(f))
    if (len(rows)!=1 or rows[0]["hex"]!=d["hex"] or rows[0]["step"]!=s["step"]
            or rows[0]["tests"]!=s["tests"] or int(rows[0]["psl"])!=d["psl"]
            or int(rows[0]["e"])!=d["energy"] or int(rows[0]["peaks"])!=len(d["peak_lags"])):
        raise ValueError("replay changed the sequence, discovery step, metrics or search budget")
    print("exact replay",n,s["mode"],"step",s["step"],
          "and edit order" if beam and trace else "")


def export(row):
    n=int(row["n"])
    h=row["hex"]
    x,stats=evaluate(h,n)
    if (stats["psl"],stats["energy"],len(stats["peak_lags"]))!=tuple(int(row[k]) for k in ("psl","e","peaks")):
        raise ValueError("CSV metrics disagree with the sequence")
    tag=row["start"]
    raw=start(n,tag)
    if sum(u!=v for u,v in zip(x,raw))!=int(row["d"]):
        raise ValueError("CSV starting distance mismatch")
    origin="Legendre search"
    if tag[0]=="b":
        # Construct the reference and check the stated distance to it.
        where=tag.split("_")[1]
        p={2048:2053,4096:4099}[n]
        r=(n-1)//4-int(where.startswith("L"))
        zero=1
        origin=f"Brest N={n-1} with added endpoint {where}, {row['d']} subsequent sign differences"
    elif tag[0] in "pq":
        p,r,zero=map(int,tag.split("~")[0][1:].split("_"))
    else:
        raise ValueError(f"unsupported starting construction {tag!r}")
    r=(r+int(row.get("phase",0)))%p
    a=construct(n,p,r,zero)
    sites=[i for i,(u,v) in enumerate(zip(x,a)) if u!=v]
    return dict(n=n,**stats,origin=origin,
                encoding="MSB first, 1 maps to +1. Zero-based indices. Omit lag zero.",
                construction=dict(prime=p,start=r,zero=zero,flip_sites=sites),
                search={k:row[k] for k in ("start","mode","seed","step","tests","target")},
                hex=h)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths",nargs="+",type=Path)
    ap.add_argument("--out",type=Path,help="create new witness JSON files from CSV winners")
    ap.add_argument("--fresh",action="store_true",help="exclude imports from search rows")
    ap.add_argument("--replay",type=Path,help="also replay the JSON files using this local Rust executable")
    ap.add_argument("--beam",action="store_true",help="only check JSONs with a deterministic beam recipe, selecting this recipe for replay")
    ap.add_argument("--level",type=int,help="export every distinct CSV sequence with PSL at most this level")
    args=ap.parse_args()
    best={}
    checked=0
    paths=[]
    for p in args.paths:
        if not p.is_dir():
            paths.append(p)
            continue
        # A run directory also has a summary, which is not a witness.
        run = (p / "trials.csv").is_file() and (p / "best.json").is_file()
        paths.extend(q for q in sorted(p.glob("*.json")) if not run or q.name != "summary.json")
    if not paths:
        ap.error("no inputs")
    for path in paths:
        if path.suffix==".json":
            d=json.loads(path.read_text(encoding="utf-8"))
            if args.beam and "beam_replay" not in d:
                continue
            verify(d)
            checked+=1
            if args.replay:
                replay(d,args.replay,args.beam)
            continue
        if args.beam:
            ap.error("--beam expects witness JSONs or their directory")
        with path.open(encoding="ascii",newline="") as f:
            for r in search_rows(f):
                if args.fresh and r["start"].startswith("b"):
                    continue
                n=int(r["n"])
                key=tuple(int(r[k]) for k in ("psl","peaks","e"))
                if args.level is not None and key[0]>args.level:
                    continue
                idx=(n,r["hex"] if args.level is not None else "")
                if args.level is not None and idx in best:
                    # Equal final strings can have different labels, shifts
                    # and edit distances. Check every advertised route.
                    export(r)
                    continue
                if idx not in best or best[idx][0]>key:
                    best[idx]=key,r
    if args.beam and not checked:
        ap.error("no deterministic beam recipes")
    for (n,_),(_,r) in sorted(best.items()):
        d=export(r)
        verify(d)
        if args.out:
            args.out.mkdir(exist_ok=True,parents=True)
            path=args.out/f"n{n}_psl{d['psl']}_e{d['energy']}.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8"))["hex"]!=d["hex"]:
                    raise FileExistsError(path)
            else:
                path.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
