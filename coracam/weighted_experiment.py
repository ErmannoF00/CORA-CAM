"""Compare query-weighted and paired-plane certificates at matched quality."""
import argparse
import csv
import json
from pathlib import Path

from .controller import baseline, run
from .experiment import load_trace, synthetic
from .memory import Geometry, traffic
from .weighted import run_weighted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/weighted'))
    p.add_argument('--trace')
    p.add_argument('--n', type=int, default=512)
    p.add_argument('--d', type=int, default=64)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--bits', nargs='+', type=int, default=[1, 3, 4])
    p.add_argument('--stride', nargs='+', type=int, default=[1, 4])
    p.add_argument('--eps', type=float, default=.05)
    p.add_argument('--page', type=int, default=16)
    p.add_argument('--segment', type=int, default=16)
    p.add_argument('--guard', type=int, default=0)
    p.add_argument('--lut')
    p.add_argument('--holdout-lut')
    p.add_argument('--holdout-cv', type=float, default=0.)
    a = p.parse_args()
    if a.holdout_lut and not a.lut:
        p.error('--holdout-lut requires --lut')
    if a.lut:
        from .spice import VoltageLUT
        lut = VoltageLUT(a.lut, sample_path=a.holdout_lut, sample_cv=a.holdout_cv,
                         enforce_rails=True)
    else:
        lut = None
    if a.trace:
        cases = [('trace', i, *x) for i, x in enumerate(load_trace(a.trace))]
    else:
        cases = [(reg, seed, *synthetic(a.n, a.d, seed, reg))
                 for reg in ('diffuse', 'spiked', 'bipolar') for seed in range(a.seeds)]
    records = []
    for reg, seed, q, k, v in cases:
        g = Geometry(a.page, len(q), v.shape[1])
        dense, _ = traffic(range((len(k) + a.page - 1) // a.page), len(k), g)
        def save(mode, bits, stride, r):
            payload, _ = traffic(r['pages'], len(k), g)
            records.append(dict(regime=reg, seed=seed, mode=mode, bits=bits,
                                stride=stride, epsilon=a.eps, payload_bytes=payload,
                                payload_fraction=payload/dense, bound=r['bound'],
                                omitted=r['omitted'], index_bytes=r['index_bytes'],
                                violated=bool(r.get('violated', r['omitted'] > r['bound'] + 1e-8)),
                                **r.get('counters', {})))
        for mode in ('dense', 'oracle', 'quest_bound'):
            save(mode, 0, 0, baseline(q, k, v, a.page, a.eps, mode))
        for bits in a.bits:
            for stride in a.stride:
                kwargs = dict(bits=bits, stride=stride, eps=a.eps, page=a.page,
                              segment=a.segment, guard=a.guard, seed=seed, lut=lut)
                for name, fn in [('paired', run), ('weighted', run_weighted)]:
                    for policy in ('all', 'adaptive'):
                        save(f'{name}_{policy}', bits, stride, fn(q, k, v, policy=policy, **kwargs))
    a.out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for r in records for key in r))
    with (a.out / 'sweep.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    summary = dict(cases=len(cases), runs=len(records), violations=sum(r['violated'] for r in records),
                   config={**vars(a), 'out': str(a.out)},
                   sensing=('independent analog voltage replay' if a.holdout_lut else
                            'calibration-set analog replay' if lut else 'bounded integer-error model'))
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if summary['violations']:
        raise SystemExit('Attention-bound violation; inspect sweep.csv')


if __name__ == '__main__':
    main()
