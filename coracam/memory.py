"""Physical burst accounting and deliberately simple bank timing proxy."""
from dataclasses import dataclass
from pathlib import Path
@dataclass(frozen=True)
class Geometry:
    page_tokens:int=16
    key_dim:int=128
    value_dim:int=128
    elem_bytes:int=2
    burst:int=64
    banks:int=16
    row_bytes:int=2048
    base:int=0
    @property
    def page_bytes(self): return self.page_tokens*(self.key_dim+self.value_dim)*self.elem_bytes
    @property
    def stride(self): return ((self.page_bytes+self.burst-1)//self.burst)*self.burst
    def addresses(self,p,n):
        valid=min(self.page_tokens,n-p*self.page_tokens)
        if valid<=0: raise ValueError('invalid page')
        return range(self.base+p*self.stride,self.base+p*self.stride+((valid*(self.key_dim+self.value_dim)*self.elem_bytes+self.burst-1)//self.burst)*self.burst,self.burst)
def traffic(pages,n,g):
    addr=[a for p in pages for a in g.addresses(p,n)]
    return len(addr)*g.burst,addr
def proxy_timing(addr,g,hit_ns=8,miss_ns=32,bus_ns=1):
    available=[0.]*g.banks; rows=[None]*g.banks; bus=0.;hits=0
    for a in addr:
        line=a//g.burst; bank=line%g.banks; row=line//g.banks//(g.row_bytes//g.burst)
        hit=rows[bank]==row;hits+=hit;ready=available[bank]+(hit_ns if hit else miss_ns)
        bus=max(bus,ready)+bus_ns;available[bank]=bus;rows[bank]=row
    return dict(proxy_ns=bus,row_hits=hits,bursts=len(addr))
def write_trace(path,addr):
    Path(path).write_text(''.join(f'LD 0x{a:x}\n' for a in addr))
