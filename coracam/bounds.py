"""Bipolar bit-plane representation and deterministic mathematical bounds.
All proofs are over real arithmetic; floating point calculations are research
references, not directed-rounded certified arithmetic.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class Encoding:
    planes: np.ndarray  # [rows, bits, dimensions], bool
    scale: np.ndarray
    residual: np.ndarray
    approx_norm: np.ndarray
    approx: np.ndarray


def encode(x, bits, clip=2.5):
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if not 1 <= bits <= 8 or not np.isfinite(x).all() or clip <= 0:
        raise ValueError('finite input, 1..8 bits and positive clip required')
    m = (1 << bits) - 1
    scale = np.minimum(np.max(np.abs(x), axis=1), clip*np.sqrt(np.mean(x*x, axis=1))) / m
    scale = np.maximum(scale, 1e-15)
    code = np.clip(np.rint((x/scale[:,None]+m)/2), 0, m).astype(np.int64)
    planes = ((code[:,None,:] >> np.arange(bits)[None,:,None]) & 1).astype(bool)
    approx = scale[:,None]*(2*code-m)
    return Encoding(planes, scale, np.linalg.norm(x-approx,axis=1), np.linalg.norm(approx,axis=1),approx)


def stages(qbits,kbits):
    return sorted([(i,j,1<<(i+j)) for i in range(qbits) for j in range(kbits)],key=lambda p:-p[2])


def logsumexp(x):
    x=np.asarray(x,dtype=float)
    if not x.size: return -np.inf
    a=np.max(x)
    if a == -np.inf: return a
    return float(a+np.log(np.exp(x-a).sum()))


def fraction(log_omit, log_seen):
    if log_omit == -np.inf: return 0.
    if log_seen == -np.inf: return 1.
    return float(np.exp(log_omit-np.logaddexp(log_omit,log_seen)))


def upper_scores(q, qe, ke, lower_weighted_h):
    d=q.size
    m=(1<<qe.planes.shape[1])-1; n=(1<<ke.planes.shape[1])-1
    center=qe.scale[0]*ke.scale*(d*m*n-2*lower_weighted_h)
    residual=qe.residual[0]*ke.approx_norm+np.linalg.norm(q)*ke.residual
    # independent norm bound avoids some extremely loose estimates
    norm=np.linalg.norm(q)*(ke.approx_norm+ke.residual)
    return np.minimum(center+residual,norm)/np.sqrt(d)+1e-10


def histogram_bound(upper, width=.5):
    """Bucket counts; upward-rounded logit endpoints, stable log-domain sum."""
    if width<=0: raise ValueError('width must be positive')
    if len(upper)==0: return -np.inf, {}
    bucket=np.ceil(np.asarray(upper)/width).astype(np.int64)
    b,n=np.unique(bucket,return_counts=True)
    return logsumexp(b*width+np.log(n)), {int(k):int(v) for k,v in zip(b,n)}


def attention(q,k,v):
    logits=k@q/np.sqrt(q.size)
    a=np.exp(logits-logsumexp(logits))
    return a@v, a, logits
