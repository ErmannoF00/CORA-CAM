"""Select a single measured configuration and test empirical voltage guard bands."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .spice import VoltageLUT

def main():
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--tech',required=True,choices=['sram','reram']);p.add_argument('--vdd',type=float,default=1);p.add_argument('--temp',type=float,default=27);p.add_argument('--cv',type=float,default=0);p.add_argument('--out',default='results/calibration');p.add_argument('--margin',type=float,default=.005);p.add_argument('--stride',type=int,default=2);p.add_argument('--holdout');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def load(path):
        return [r for r in csv.DictReader(open(path,newline='')) if r['tech']==a.tech and float(r['vdd'])==a.vdd and float(r['temp'])==a.temp and float(r['cv'])==a.cv]
    rows=load(a.csv)
    if not rows: raise ValueError('no matching measurements')
    lutpath=out/'lut.csv'
    with lutpath.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lut=VoltageLUT(lutpath,a.margin);thresholds=[]
    for width in sorted({int(r['width']) for r in rows}):
        for t in range(a.stride,width+1,a.stride):
            safe=min(min(lut.data[width,h]) for h in range(t))-a.margin
            thresholds.append(dict(width=width,threshold=t,reference_v=safe))
    (out/'thresholds.json').write_text(json.dumps(thresholds,indent=2))
    report={'calibration_samples':len(rows),'margin_v':a.margin,'thresholds':len(thresholds),'holdout_samples':0,'false_lower_bound':None,'note':'Empirical envelope; no deterministic statistical or worst-case guarantee.'}
    if a.holdout:
        test=load(a.holdout);overlap={(r['width'],r['distance'],r['seed']) for r in rows}&{(r['width'],r['distance'],r['seed']) for r in test}
        if overlap: raise ValueError('holdout overlaps calibration seeds')
        errors=[]
        for r in test:
            h=int(r['distance']);w=int(r['width']);v=float(r['ml_sample']);eligible=[x['threshold'] for x in thresholds if x['width']==w and v<x['reference_v']];errors.append(max(eligible,default=0)-h)
        report.update(holdout_samples=len(test),false_lower_bound=sum(e>0 for e in errors),max_overestimate=max(errors,default=None))
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
