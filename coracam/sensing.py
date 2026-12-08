"""Abstract threshold CAM and optional empirical distance LUT.
The bounded-error proxy is an explicit assumption, NOT derived from silicon.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class Counters:
    row_senses: int=0
    bit_compares: int=0
    bank_broadcast_bits: int=0
    sweeps: int=0
    row_updates: int=0
    digital_bits: int=0
    histogram_rows: int=0
    histogram_reductions: int=0
    page_reduction_rows: int=0
    page_reductions: int=0
    refined_stages: int=0
    fetched_pages: int=0

class ThresholdCAM:
    def __init__(self, segment=16, stride=2, guard=0, seed=1, bank_rows=64, lut=None):
        if min(segment,stride,bank_rows)<1 or guard<0: raise ValueError('invalid sensing config')
        self.segment,self.stride,self.guard,self.bank_rows=segment,stride,guard,bank_rows
        self.rng=np.random.default_rng(seed); self.lut=lut
    def compare(self, q, k, row_ids, c):
        """Return lower distance using shared thresholds; count each threshold evaluation.
        Every segment is physically re-evaluated for every threshold (no free sample/hold).
        Row-specific enables are assumed; shared bank drivers count activated banks.
        """
        h=np.zeros(len(k),dtype=np.int64)
        banks=len(np.unique(row_ids//self.bank_rows))
        for start in range(0,len(q),self.segment):
            width=min(self.segment,len(q)-start)
            true=np.count_nonzero(k[:,start:start+width]!=q[start:start+width],axis=1)
            thresholds=np.arange(self.stride,width+1,self.stride)
            if self.lut is None:
                observed=true+self.rng.integers(-self.guard,self.guard+1,size=len(k))
                # T asserts only when true distance >= T, even at max positive error.
                lower=np.zeros(len(k),dtype=np.int64)
                for t in thresholds: lower=np.where(observed>=t+self.guard,t,lower)
            else:
                lower=self.lut.lower(true,width,thresholds,self.rng)
            h+=lower
            c.row_senses+=len(k)*len(thresholds)
            c.bit_compares+=len(k)*width*len(thresholds)
            c.bank_broadcast_bits+=banks*width*len(thresholds)
            c.sweeps+=len(thresholds)
            c.row_updates+=len(k)
            c.digital_bits+=len(k)*width
        return h
