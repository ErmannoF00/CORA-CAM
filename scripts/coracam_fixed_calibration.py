#!/usr/bin/env python3
"""Freeze CAM sample instants, extract measured LUTs and test independent RAW data.
Requires coracam_audit_raw.py next to this file. Analog-voltage proxy only;
no physical comparator, PVT, or statistical certificate is implied.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from coracam_audit_raw import read_raw

# Chosen on previous nominal tuning data, never on the holdout.
TIMES = {('sram', 4): 8.273, ('sram', 8): 8.273, ('sram', 16): 8.283,
         ('reram', 4): 8.353, ('reram', 8): 8.318, ('reram', 16): 8.312}

def write_csv(path, rows):
    if not rows:
        raise ValueError(f'empty table: {path}')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)

def load(root, widths):
    meta = json.loads((root/'manifest.json').read_text())
    with (root/'measurements.csv').open(newline='') as f:
        csvrows = list(csv.DictReader(f))
    byfile = {r['file']: r for r in csvrows}
    if len(byfile) != len(csvrows) or len(meta) != len(byfile) or {m['file'] for m in meta} != set(byfile):
        raise ValueError(f'{root}: manifest/CSV mismatch')
    data = defaultdict(list)
    for m in meta:
        tech,w,h,seed = m['tech'],int(m['width']),int(m['distance']),int(m['seed'])
        if w not in widths: continue
        cv = float(m['cv'])
        if (float(m['vdd']),float(m['temp']),float(m['ref'])) != (1.,27.,.5):
            raise ValueError('This protocol is restricted to nominal VDD, temperature and reference')
        old = byfile[m['file']]
        if old['tech'] != tech or any(float(old[k]) != float(m[k]) for k in ('width','distance','seed','cv','vdd','temp','ref')):
            raise ValueError(f'metadata mismatch: {m["file"]}')
        ts = TIMES[tech,w]
        t,v = read_raw(root/Path(m['file']).with_suffix('.raw'))
        if t[0] > ts*1e-9 or t[-1] < 12.99e-9:
            raise ValueError(f'incomplete waveform {m["file"]}')
        mv = float(np.interp(ts*1e-9,t,v['V(ml)']))
        if not np.isfinite(mv): raise ValueError('nonfinite voltage')
        data[tech,w,cv].append(dict(old, ml_sample=mv, sample_ns=ts,
            ml_sample_original_v=old['ml_sample']))
    for (tech,w,cv),rows in data.items():
        pairs = [(int(r['distance']),int(r['seed'])) for r in rows]
        seeds = {s for h,s in pairs}
        if len(pairs)!=len(set(pairs)) or set(pairs)!={(h,s) for h in range(w+1) for s in seeds}:
            raise ValueError(f'incomplete distance/seed grid {(tech,w,cv)}')
    for tech in ('sram','reram'):
        for w in widths:
            if (tech,w,0.) not in data: raise ValueError(f'missing nominal {tech} {w}')
    return data

def refs(rows,w,margin,stride):
    low={h:min(float(r['ml_sample']) for r in rows if int(r['distance'])==h) for h in range(w+1)}
    return {t:min(low[h] for h in range(t))-margin for t in range(stride,w+1,stride)}

def evaluate(rows,thresholds,stride):
    errors=[]; shortfalls=[]; missed=0; assertions=0
    for r in rows:
        h=int(r['distance']); v=float(r['ml_sample'])
        lower=max((t for t,ref in thresholds.items() if v<ref),default=0)
        errors.append(max(0,lower-h)); shortfalls.append(max(0,h-lower))
        missed+=int(lower < (h//stride)*stride)
        assertions+=int(lower>0)
    return dict(samples=len(rows),unsafe=sum(e>0 for e in errors),max_overestimate=max(errors),
        mean_distance_shortfall=float(np.mean(shortfalls)),below_ideal_stride=missed,
        rows_asserting_any_threshold=assertions)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--holdout',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--width',type=int,nargs='+',default=[8,16])
    p.add_argument('--margin-mv',type=float,default=5.);a=p.parse_args()
    if not np.isfinite(a.margin_mv) or a.margin_mv<0: p.error('invalid margin')
    if not set(a.width)<={4,8,16}:p.error('unsupported width')
    train=load(a.train,a.width);test=load(a.holdout,a.width) if a.holdout else {}
    margin=a.margin_mv/1000; a.out.mkdir(parents=True,exist_ok=True)
    summary=[]; thresholds_all=[]; eval_rows=[]
    for tech in ('sram','reram'):
        dst=a.out/tech;dst.mkdir(exist_ok=True)
        nominal=[]; counts=0;unsafe=0
        for w in a.width:
            tr=train[tech,w,0.]; nominal.extend(tr)
            train_seeds={int(r['seed']) for r in tr}
            for (te,wi,cv),rows in test.items():
                if (te,wi)!=(tech,w):continue
                if train_seeds & {int(r['seed']) for r in rows}:raise ValueError(f'overlapping seeds {tech} {w} {cv}')
                eval_rows.extend(rows)
            for stride in (1,2,4):
                th=refs(tr,w,margin,stride)
                for t,ref in th.items():
                    thresholds_all.append(dict(tech=tech,width=w,stride=stride,threshold=t,reference_v=ref,inside_rails=0<ref<1,sample_ns=TIMES[tech,w]))
                for (te,wi,cv),rows in sorted(test.items()):
                    if (te,wi)!=(tech,w):continue
                    result=evaluate(rows,th,stride)
                    summary.append(dict(tech=tech,width=w,cv=cv,stride=stride,sample_ns=TIMES[tech,w],margin_mv=a.margin_mv,**result))
                    if cv==0 and stride==1: counts+=result['samples'];unsafe+=result['unsafe']
        write_csv(dst/'lut.csv',nominal)
        (dst/'report.json').write_text(json.dumps(dict(margin_v=margin,calibration_samples=len(nominal),holdout_samples=counts,false_lower_bound=unsafe if counts else None,
            note='Nominal stride-1 analog-voltage holdout only. Existing VoltageLUT samples training distributions, not independent holdout. No comparator or hardware certificate.'),indent=2))
    write_csv(a.out/'thresholds.csv',thresholds_all)
    if summary: write_csv(a.out/'holdout_summary.csv',summary);write_csv(a.out/'holdout_voltages.csv',eval_rows)
    for r in summary:
        print(f"{r['tech']:5} w={r['width']:2} cv={r['cv']:g} stride={r['stride']} unsafe={r['unsafe']}/{r['samples']} below-ideal={r['below_ideal_stride']} mean shortfall={r['mean_distance_shortfall']:.3f}")
    print('Analog-only calibration written:',a.out)
    if not test: print('NO independent holdout evaluated')
    elif any(r['unsafe'] for r in summary): print('WARNING: unsafe empirical threshold assertions found; do not claim a valid hardware bound')
    else: print('Zero observed unsafe assertions on supplied holdout; not a deterministic guarantee')

if __name__=='__main__':main()
