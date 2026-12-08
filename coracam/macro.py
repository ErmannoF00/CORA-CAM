"""Generate a 2-row, 2-segment demonstration with shared search lines.
Each physical row/segment has independent precharge, eval footer and sense enable.
Generic characterization testbench: bitline write drivers are not shared.
"""
from pathlib import Path
import argparse,shutil
from .spice import ROOT

def macro(tech='sram',width=8):
    if tech not in ('sram','reram') or width<2: raise ValueError('bad macro')
    lines=['* 2 rows x 2 independently enabled segments; shared SL per segment','.include cells.lib','Vcell vc 0 1','Vpre vp 0 1','Vdrv vd 0 1','Vsen vs 0 1','Vwrite vw 0 1','Vwl wl 0 PWL(0 0 0.2n 0 0.25n 1 2n 1 2.05n 0)','Vref ref 0 0.5']
    for seg in range(2):
        for b in range(width):
            q=(seg+b)%2;tag=f'{seg}_{b}'
            lines += [f'Vq{tag} qi{tag} 0 PWL(0 0 2.5n 0 2.55n {q} 6.1n {q} 6.15n 0)',f'Xqb{tag} qi{tag} slb{tag} vd inv',f'Xq{tag} slb{tag} sl{tag} vd inv',f'Csl{tag} sl{tag} 0 2f',f'Cslb{tag} slb{tag} 0 2f']
        for row in range(2):
            tag=f'{row}_{seg}';active=not(row==1 and seg==1)
            pre='PWL(0 0 3n 0 3.05n 1 6n 1 6.05n 0)' if active else '1'
            ev='PWL(0 0 3.1n 0 3.15n 1 5.9n 1 5.95n 0)' if active else '0'
            sen='PWL(0 0 3.1n 0 3.15n 0.65 5.9n 0.65 5.95n 0)' if active else '0'
            lines += [f'Vp{tag} prein{tag} 0 {pre}',f'Ve{tag} ein{tag} 0 {ev}',f'Vs{tag} se{tag} 0 {sen}',f'Xpi{tag} prein{tag} preb{tag} vd inv',f'Xpo{tag} preb{tag} pre{tag} vd inv',f'Xei{tag} ein{tag} eib{tag} vd inv',f'Xeo{tag} eib{tag} en{tag} vd inv',f'Mp{tag} ml{tag} pre{tag} vp vp P W=4u L=0.18u',f'Mf{tag} foot{tag} en{tag} 0 0 N W=8u L=0.18u',f'Cml{tag} ml{tag} 0 {4+1.5*width}f',f'Xs{tag} ml{tag} ref se{tag} out{tag} vs sense']
            for b in range(width):
                bit=((seg+b)%2) ^ int(b<row*2+seg);cell=f'{tag}_{b}';sl=f'{seg}_{b}'
                if tech=='sram': lines += [f'Vd{cell} di{cell} 0 {bit}',f'Xdb{cell} di{cell} blb{cell} vw inv',f'Xd{cell} blb{cell} bl{cell} vw inv',f'Xc{cell} bl{cell} blb{cell} wl sl{sl} slb{sl} ml{tag} foot{tag} vc sramcam']
                else:
                    r0,r1=('40k','4meg') if bit==0 else ('4meg','40k');lines += [f'Xc{cell} sl{sl} slb{sl} ml{tag} foot{tag} reramcam R0={r0} R1={r1}']
            lines += [f'.meas tran ml_{tag} FIND V(ml{tag}) AT=3.65n',f'.meas tran cmp_{tag} FIND V(out{tag}) AT=3.65n']
    lines += ['.tran 0 8n 0 5p','.meas tran e_array INTEG (-V(vc)*I(Vcell)-V(vp)*I(Vpre)-V(vd)*I(Vdrv)-V(vs)*I(Vsen)) FROM=2.2n TO=8n','.end']
    return '\n'.join(lines)+'\n'
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='circuits/demo');p.add_argument('--width',type=int,default=8);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);shutil.copy(ROOT/'circuits/cells.lib',out/'cells.lib')
    for tech in ('sram','reram'):(out/f'{tech}_2x2_segmented.cir').write_text(macro(tech,a.width))
if __name__=='__main__':main()
