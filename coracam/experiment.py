"""Reproducible benchmark; synthetic by default, real NPZ traces optional."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .controller import run,baseline
from .memory import Geometry,traffic,proxy_timing,write_trace

def synthetic(n,d,seed,regime):
    r=np.random.default_rng(seed)
    q=r.normal(size=d);k=r.normal(size=(n,d));v=r.normal(size=(n,d))
    if regime=='spiked':
        chosen=r.choice(n,max(1,n//64),replace=False);k[chosen]+=2.0*q
    elif regime=='bipolar':
        q=np.sign(q);k=np.sign(k); chosen=r.choice(n,max(1,n//64),replace=False);k[chosen]=q
    elif regime!='diffuse': raise ValueError(regime)
    return q,k,v

def load_trace(path):
    z=np.load(path,allow_pickle=False);q,k,v=z['q'],z['k'],z['v']
    if q.ndim==1: q,k,v=q[None],k[None],v[None]
    for i in range(len(q)):
        length=int(z['lengths'][i]) if 'lengths' in z else len(k[i]);yield q[i],k[i,:length],v[i,:length]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/synthetic');p.add_argument('--trace');p.add_argument('--n',type=int,default=512);p.add_argument('--d',type=int,default=64);p.add_argument('--seeds',type=int,default=3);p.add_argument('--bits',type=int,nargs='+',default=[1,3]);p.add_argument('--eps',type=float,nargs='+',default=[.05,.15]);p.add_argument('--stride',type=int,nargs='+',default=[1,4]);p.add_argument('--guard',type=int,nargs='+',default=[0,1]);p.add_argument('--page',type=int,default=16);p.add_argument('--segment',type=int,default=16);p.add_argument('--lut');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lut=None
    if a.lut:
        from .spice import VoltageLUT
        lut=VoltageLUT(a.lut)
    cases=[(reg,seed,*synthetic(a.n,a.d,seed,reg)) for reg in ('diffuse','spiked','bipolar') for seed in range(a.seeds)] if not a.trace else [('trace',i,*x) for i,x in enumerate(load_trace(a.trace))]
    records=[];example=False
    def save(reg,seed,q,k,v,eps,mode,config,r):
        nonlocal example
        g=Geometry(a.page,len(q),v.shape[1]);b,addr=traffic(r['pages'],len(k),g);dense,_=traffic(range((len(k)+a.page-1)//a.page),len(k),g)
        rec=dict(regime=reg,seed=seed,epsilon=eps,mode=mode,**config,tokens=r['tokens'],total_tokens=len(k),payload_bytes=b,dense_bytes=dense,payload_fraction=b/dense,omitted=r['omitted'],bound=r['bound'],index_bytes=r['index_bytes'],error=r.get('error',float('nan')),error_bound=r.get('error_bound',float('nan')),violated=r.get('violated',r['omitted']>r['bound']+1e-8),**r.get('counters',{}),**proxy_timing(addr,g));records.append(rec)
        if not example and mode=='adaptive' and reg in ('spiked','trace'):
            (out/'example_events.json').write_text(json.dumps(r['events'],indent=2));write_trace(out/'example_hbm.trace',addr);example=True
    for reg,seed,q,k,v in cases:
        for eps in a.eps:
            for mode in ('dense','oracle','quest_bound'):
                save(reg,seed,q,k,v,eps,mode,dict(bits=0,stride=0,guard=0),baseline(q,k,v,a.page,eps,mode))
            for bits in a.bits:
                for stride in a.stride:
                    for guard in a.guard:
                        if lut is not None and guard!=0: continue
                        for mode in ('adaptive','all','fetch'):
                            r=run(q,k,v,bits=bits,eps=eps,page=a.page,segment=a.segment,stride=stride,guard=guard,seed=seed,policy=mode,lut=lut)
                            save(reg,seed,q,k,v,eps,mode,dict(bits=bits,stride=stride,guard=guard),r)
    keys=list(dict.fromkeys(k for row in records for k in row));
    with (out/'sweep.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(records)
    summary=dict(cases=len(cases),runs=len(records),violations=sum(r['violated'] for r in records),source=str(a.trace or 'synthetic'),sensing='empirical LUT (not certified)' if lut else 'bounded integer-error proxy',config=vars(a))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

    from .plot import make_plot
    make_plot(records,out/'retrieval.png')
    if summary['violations']:
        raise SystemExit('Attention-bound violation; inspect sweep.csv')
if __name__=='__main__':main()
