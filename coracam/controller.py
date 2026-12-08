"""Reference controller; exact payload accessed only by fetch().
Offline evaluation computes dense reference separately. No oracle in policy.
"""
from dataclasses import asdict
import numpy as np
from .bounds import encode, stages, upper_scores, histogram_bound, fraction, logsumexp, attention
from .sensing import ThresholdCAM, Counters

class Payload:
    def __init__(self,k,v,page):
        self.k,self.v,self.page=k,v,page; self.reads=[]
    def fetch(self,p):
        self.reads.append(int(p)); a=p*self.page; b=min(len(self.k),a+self.page)
        return np.arange(a,b),self.k[a:b],self.v[a:b]


def run(q,k,v,*,bits=3,page=16,eps=.05,segment=16,stride=2,guard=0,seed=1,policy='adaptive',bucket=.5,lut=None):
    q,k,v=map(lambda a:np.asarray(a,dtype=np.float64),(q,k,v))
    if q.ndim!=1 or k.ndim!=2 or v.ndim!=2 or k.shape!=(len(v),len(q)) or not len(k) or not 0<eps<1 or page<1: raise ValueError('invalid shapes or parameters')
    if policy not in ('adaptive','all','fetch'): raise ValueError(policy)
    qe,ke=encode(q,bits),encode(k,bits) # offline/on-append index creation; no runtime full key scan
    cam=ThresholdCAM(segment,stride,guard,seed,lut=lut); c=Counters(); order=stages(bits,bits)
    n=len(k); ids=np.arange(n); live=np.ones(n,dtype=bool); lower=np.zeros(n,dtype=np.int64)
    store=Payload(k,v,page); seen_s=[]; seen_v=[]; seen_ids=[]; j=0; events=[]; prev_gain=None
    def bound():
        u=upper_scores(q,qe,ke,lower)
        z,hist=histogram_bound(u[live],bucket)
        c.histogram_rows+=int(live.sum()); c.histogram_reductions+=1
        return u,z,hist
    u,z,hist=bound(); zs=-np.inf
    while True:
        cert=fraction(z,zs)
        if cert<=eps or not live.any(): break
        active=ids[live]
        # Per-page histogram-derived upper mass, not oracle scores. This is a
        # reference reduction; physical bucket classifiers/priority encoders cost energy.
        b=np.ceil(u[active]/bucket)*bucket
        pids=active//page
        npages=(n+page-1)//page
        mx=np.full(npages,-np.inf);np.maximum.at(mx,pids,b)
        sums=np.bincount(pids,weights=np.exp(b-mx[pids]),minlength=npages)
        masses=np.full(npages,-np.inf);present=sums>0;masses[present]=mx[present]+np.log(sums[present])
        best=int(np.argmax(masses))
        c.page_reduction_rows+=len(active);c.page_reductions+=1
        # A simple, auditable controller: interleave refinement with retrieval.
        # Refinement is justified by previous observed tightening; bootstrap with
        # one stage. If previous stage had little effect, fetch; then try again
        # after a page fetch if stages remain. No dense logits used here.
        refine=j<len(order) and (policy=='all' or (policy=='adaptive' and (j==0 or (prev_gain is not None and prev_gain>.15) or (events and events[-1]['action']=='fetch' and len(store.reads)%4==0))))
        if refine:
            i,l,w=order[j]; old=z
            lower[active]+=w*cam.compare(qe.planes[0,i],ke.planes[active,l],active,c)
            j+=1;c.refined_stages+=1
            u,z,hist=bound();prev_gain=max(0.,old-z)
            events.append(dict(action='refine',stage=j,remaining=int(live.sum()),bound=fraction(z,zs)))
        else:
            take,keys,vals=store.fetch(best)
            if not live[take].all(): raise AssertionError('duplicate page')
            seen_s.extend(keys@q/np.sqrt(len(q)));seen_v.extend(vals);seen_ids.extend(take.tolist());live[take]=False
            c.fetched_pages+=1;zs=logsumexp(seen_s);u,z,hist=bound()
            events.append(dict(action='fetch',page=best,remaining=int(live.sum()),bound=fraction(z,zs)))
    # Exact evaluation, never used to make controller decisions.
    dense,a,logits=attention(q,k,v)
    seen_s=np.asarray(seen_s); seen_v=np.asarray(seen_v)
    out=np.exp(seen_s-logsumexp(seen_s))@seen_v
    omitted=float(a[live].sum()); err=float(np.linalg.norm(dense-out)); vnorm=float(np.linalg.norm(v,axis=1).max())
    return dict(bound=cert,omitted=omitted,error=err,error_bound=2*vnorm*cert,violated=bool(omitted>cert+1e-8 or err>2*vnorm*cert+1e-8),pages=store.reads,tokens=len(seen_ids),total_tokens=n,events=events,counters=asdict(c),index_bytes=int(np.ceil(n*len(q)*bits/8)+n*12),query_bits=bits*len(q),stages=j)


def baseline(q,k,v,page,eps,mode):
    """Oracle (unattainable selection floor) or Quest-like exact page min/max bound.
    Both fetch whole pages. Quest-like is our certified variant, not official Quest.
    """
    out,a,s=attention(q,k,v); n=len(k); groups=[np.arange(i,min(n,i+page)) for i in range(0,n,page)]
    if mode=='oracle': upper=np.array([logsumexp(s[g]) for g in groups])
    elif mode=='quest_bound': upper=np.array([np.log(len(g))+np.maximum(q*k[g].min(0),q*k[g].max(0)).sum()/np.sqrt(len(q)) for g in groups])
    elif mode=='dense': upper=np.zeros(len(groups))
    else: raise ValueError(mode)
    order=np.argsort(-upper,kind='stable'); rem=np.ones(len(groups),bool); seen=[]; selected=[]
    for p in order:
        seen.extend(groups[p]);selected.append(int(p));rem[p]=False
        cert=fraction(logsumexp(upper[rem]),logsumexp(s[seen]))
        if mode!='dense' and cert<=eps: break
    return dict(tokens=len(seen),pages=selected,bound=cert,omitted=float(max(0.,1-a[seen].sum())),index_bytes=0 if mode in ('dense','oracle') else len(groups)*len(q)*2*4)
