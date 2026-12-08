"""Sensitivity model. Parameters must be calibrated before hardware claims.
Equal algorithm digital comparator uses a single segment read/popcount to
produce the same quantized lower distance; analog uses repeated thresholds.
"""
import argparse,csv,json,itertools
from pathlib import Path

def ledger(r,*,cam_row_pj=.1,cam_bit_pj=.005,broadcast_bit_pj=.01,digital_bit_pj=.05,reduce_row_pj=.05,update_row_pj=.02,hbm_byte_pj=20.,control_event_pj=2.,index_write_bit_pj=0.,reuse=1):
    n=lambda k:float(r.get(k,0) or 0)
    # row_updates = active rows per segment; digital reads one segment per
    # update. bit_compares counts repeated thresholds, so derive actual digital
    # bit operations from stage segment widths via explicit counter below.
    digital_bits=n('digital_bits')
    common=(n('histogram_rows')+n('page_reduction_rows'))*reduce_row_pj+n('row_updates')*update_row_pj+(n('histogram_reductions')+n('page_reductions'))*control_event_pj+n('payload_bytes')*hbm_byte_pj+n('index_bytes')*8*index_write_bit_pj/reuse
    cam=n('row_senses')*cam_row_pj+n('bit_compares')*cam_bit_pj+n('bank_broadcast_bits')*broadcast_bit_pj
    digital=digital_bits*digital_bit_pj
    return dict(cam_search_pj=cam,digital_search_pj=digital,common_pj=common,cam_total_proxy_pj=common+cam,digital_total_proxy_pj=common+digital,dense_payload_pj=n('dense_bytes')*hbm_byte_pj,cam_break_even_row_pj=(digital-n('bit_compares')*cam_bit_pj-n('bank_broadcast_bits')*broadcast_bit_pj)/n('row_senses') if n('row_senses') else float('nan'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--csv',default='results/synthetic/sweep.csv');p.add_argument('--out',default='results/synthetic/energy_sensitivity.csv');p.add_argument('--cam-row-pj',type=float,nargs='+',default=[.01,.1,1]);p.add_argument('--digital-bit-pj',type=float,nargs='+',default=[.01,.05,.2]);p.add_argument('--hbm-byte-pj',type=float,nargs='+',default=[5,20]);a=p.parse_args();rows=[]
    for r in csv.DictReader(open(a.csv,newline='')):
        if r['mode'] not in ('adaptive','all') or r['guard']!='0':continue
        for cam,dig,hbm in itertools.product(a.cam_row_pj,a.digital_bit_pj,a.hbm_byte_pj):
            rows.append(dict(regime=r['regime'],seed=r['seed'],epsilon=r['epsilon'],mode=r['mode'],bits=r['bits'],stride=r['stride'],guard=r['guard'],cam_row_pj=cam,digital_bit_pj=dig,hbm_byte_pj=hbm,**ledger(r,cam_row_pj=cam,digital_bit_pj=dig,hbm_byte_pj=hbm)))
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('hypothetical energy scenarios:',len(rows))
if __name__=='__main__':main()
