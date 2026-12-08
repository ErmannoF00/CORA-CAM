import numpy as np
import pytest
from coracam.bounds import encode,stages,upper_scores,histogram_bound,logsumexp,fraction
from coracam.sensing import ThresholdCAM,Counters
from coracam.controller import run,baseline
from coracam.experiment import synthetic
from coracam.memory import Geometry,traffic,proxy_timing
from coracam.energy import ledger

@pytest.mark.parametrize('bits',[1,2,3,4])
def test_progressive_bound(bits):
    rng=np.random.default_rng(42);q=rng.normal(size=31);k=rng.normal(size=(101,31));qe,ke=encode(q,bits),encode(k,bits)
    lower=np.zeros(len(k),int);last=upper_scores(q,qe,ke,lower);true=k@q/np.sqrt(len(q))
    for i,j,w in stages(bits,bits):
        lower+=w*np.count_nonzero(qe.planes[0,i]!=ke.planes[:,j],axis=1)
        u=upper_scores(q,qe,ke,lower);assert np.all(u>=true-1e-8);assert np.all(u<=last+1e-10);last=u
    m=(1<<bits)-1
    assert np.allclose(qe.scale[0]*ke.scale*(len(q)*m*m-2*lower),ke.approx@qe.approx[0])

@pytest.mark.parametrize('guard',[0,1,3])
def test_sensing_lower_bound(guard):
    r=np.random.default_rng(55);q=r.integers(0,2,37).astype(bool);k=r.integers(0,2,(200,37)).astype(bool);c=Counters();cam=ThresholdCAM(16,3,guard)
    d=cam.compare(q,k,np.arange(len(k)),c);assert np.all(d<=np.count_nonzero(k!=q,axis=1));assert c.digital_bits==len(k)*len(q);assert c.row_senses==200*(5+5+1)

def test_histogram():
    x=np.array([-1000.,-2.,-.3,5.,5.]);z,h=histogram_bound(x,.25);assert z>=logsumexp(x)-1e-10;assert sum(h.values())==len(x);assert histogram_bound([])[0]==-np.inf;assert fraction(-np.inf,0)==0

@pytest.mark.parametrize('regime',['diffuse','spiked','bipolar'])
@pytest.mark.parametrize('policy',['adaptive','all','fetch'])
def test_retrieval(regime,policy):
    q,k,v=synthetic(101,31,9,regime);r=run(q,k,v,bits=3,page=8,eps=.08,stride=3,guard=2,policy=policy)
    assert r['bound']<=.08+1e-10 and not r['violated'];assert r['omitted']<=r['bound']+1e-9;assert len(set(r['pages']))==len(r['pages']);assert r['tokens']==sum(min(8,len(k)-p*8) for p in r['pages'])

def test_bipolar_tight():
    q,k,v=synthetic(128,64,5,'bipolar');r=run(q,k,v,bits=1,page=1,stride=1,eps=.15,policy='all');assert r['tokens']<128 and not r['violated']

def test_baselines():
    q,k,v=synthetic(103,17,12,'spiked')
    for mode in ('dense','oracle','quest_bound'):
        r=baseline(q,k,v,8,.1,mode);assert r['omitted']<=.1+1e-8 and r['omitted']<=r['bound']+1e-8

def test_geometry():
    g=Geometry(3,5,7,2);b,a=traffic([1,0],5,g);assert b==192 and len(a)==3 and len(set(a))==3;assert proxy_timing(a,g)['bursts']==3

def test_energy():
    r={'digital_bits':100,'bit_compares':200,'row_senses':10,'payload_bytes':1000};x=ledger(r);assert x['cam_total_proxy_pj']>x['common_pj'] and x['digital_total_proxy_pj']>x['common_pj']
