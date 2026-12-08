"""Page-local interval certificates: development probe for CORA-CAM v0.2.
FP64 reference arithmetic; nominal voltage replay is not a hardware guarantee.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from coracam.bounds import fraction, logsumexp
from coracam.experiment import load_trace
from coracam.memory import Geometry, traffic
from coracam.spice import VoltageLUT


class DistanceModel:
    def __init__(self, segment, stride, lut=None):
        self.thresholds = np.arange(stride, segment + 1, stride)
        self.stride = stride
        self.table = None
        if lut is not None:
            refs = [(t, min(min(lut.data[segment, h]) for h in range(t)) - lut.margin)
                    for t in self.thresholds]
            refs = [(t, ref) for t, ref in refs if 0 < ref < lut.vdd]
            self.table = [np.array([max((t for t, ref in refs if v < ref), default=0)
                                    for v in lut.samples[segment, h]], dtype=int)
                          for h in range(segment + 1)]

    def lower(self, distance, rng):
        if self.table is None:
            return distance // self.stride * self.stride
        result = np.empty_like(distance)
        for h in np.unique(distance):
            mask = distance == h
            result[mask] = rng.choice(self.table[h], size=int(mask.sum()))
        return result


def evaluate(q, k, v, *, page=16, bits=4, segment=16, stride=1,
             mode='full', eps=.05, seed=0, lut=None):
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    n, d = k.shape
    if not (n and d % segment == 0 and 1 <= stride <= segment and 1 <= bits <= 8 and 0 < eps < 1 and page > 0):
        raise ValueError('invalid parameters; full segments required')
    pages = [np.arange(i, min(i + page, n)) for i in range(0, n, page)]
    lo = np.array([k[ids].min(0) for ids in pages])
    hi = np.array([k[ids].max(0) for ids in pages])
    span = hi - lo
    levels = 1 << bits
    codes = [np.clip(np.floor(np.divide(k[ids] - lo[p], span[p],
                   out=np.zeros_like(k[ids]), where=span[p] > 0) * levels),
                   0, levels - 1).astype(np.int64) for p, ids in enumerate(pages)]
    scale = np.sqrt(d)
    box = np.maximum(q * lo, q * hi).sum(1) / scale
    weights = span * np.abs(q) / (levels * scale)
    upper = [np.full(len(ids), box[p] + 1e-10) for p, ids in enumerate(pages)]
    masses = np.array([logsumexp(u) for u in upper])
    logits = k @ q / scale  # Offline reference; used for selection only in oracle mode.
    live = np.ones(len(pages), dtype=bool)
    next_plane = np.full(len(pages), bits - 1)
    selected, seen = [], []
    row_senses = unsafe_distances = distance_samples = unsafe_logits = prefix_sorts = 0
    model = DistanceModel(segment, stride, lut)
    rng = np.random.default_rng(seed)
    prefixes = {}

    def refine(p, plane, exact_positions=False):
        nonlocal row_senses, unsafe_distances, distance_samples, unsafe_logits, prefix_sorts
        mismatch = (((codes[p] >> plane) & 1) != (q >= 0))
        if exact_positions:
            deficit = mismatch @ weights[p]
        else:
            if p not in prefixes:
                prefixes[p] = [np.r_[0., np.cumsum(np.sort(weights[p, j:j + segment]))]
                               for j in range(0, d, segment)]
                prefix_sorts += d // segment
            deficit = np.zeros(len(mismatch))
            for g, j in enumerate(range(0, d, segment)):
                true = mismatch[:, j:j + segment].sum(1)
                lower = model.lower(true, rng)
                unsafe_distances += int(np.sum(lower > true))
                distance_samples += len(true)
                deficit += prefixes[p][g][lower]
                # Configured threshold evaluations, including disabled rails.
                row_senses += len(true) * len(model.thresholds)
        upper[p] -= (1 << plane) * deficit
        unsafe_logits += int(np.sum(upper[p] < logits[pages[p]] - 1e-8))
        masses[p] = logsumexp(upper[p])
        next_plane[p] = plane - 1

    if mode in ('full', 'digital_interval'):
        for p in range(len(pages)):
            for plane in range(bits - 1, -1, -1):
                refine(p, plane, exact_positions=mode == 'digital_interval')
    elif mode == 'oracle':
        masses = np.array([logsumexp(logits[ids]) for ids in pages])
    elif mode not in ('selective', 'box'):
        raise ValueError(mode)

    seen_logmass = -np.inf
    while live.any():
        if fraction(logsumexp(masses[live]), seen_logmass) <= eps:
            break
        p = int(np.argmax(np.where(live, masses, -np.inf)))
        if mode == 'selective' and next_plane[p] >= 0:
            refine(p, int(next_plane[p]))
            continue
        selected.append(p)
        seen.extend(pages[p])
        fetched = k[pages[p]] @ q / scale
        seen_logmass = np.logaddexp(seen_logmass, logsumexp(fetched))
        live[p] = False
    cert = fraction(logsumexp(masses[live]), seen_logmass)
    omitted_ids = np.concatenate([ids for p, ids in enumerate(pages) if live[p]]) if live.any() else np.empty(0, int)
    norm = logsumexp(logits)
    omitted = float(np.exp(logits[omitted_ids] - norm).sum())
    seen = np.asarray(seen, dtype=int)
    dense = np.exp(logits - norm) @ v
    sparse = np.exp(logits[seen] - seen_logmass) @ v[seen]
    error = float(np.linalg.norm(dense - sparse))
    error_bound = float(2 * np.linalg.norm(v, axis=1).max() * cert)
    geometry = Geometry(page, d, v.shape[1])
    payload = traffic(selected, n, geometry)[0]
    dense_bytes = traffic(range(len(pages)), n, geometry)[0]
    uses_codes = mode in ('selective', 'full', 'digital_interval')
    # FP32 extrema and bit-packed codes; excludes implementation state/area.
    index_bytes = 0 if mode == 'oracle' else lo.size * 8 + ((n*d*bits+7)//8 if uses_codes else 0)
    return dict(payload_bytes=payload, dense_bytes=dense_bytes, payload_fraction=payload/dense_bytes,
                omitted=omitted, bound=cert, error=error, error_bound=error_bound,
                unsafe_distances=unsafe_distances, distance_samples=distance_samples,
                unsafe_logits=unsafe_logits, violated=bool(unsafe_distances or unsafe_logits or
                    omitted > cert + 1e-8 or error > error_bound + 1e-8 or cert > eps + 1e-8),
                row_senses=row_senses, prefix_sorts=prefix_sorts, fetched_pages=len(selected),
                index_bytes=index_bytes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path, required=True)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bits', type=int, nargs='+', default=[2, 4])
    p.add_argument('--segment', type=int, nargs='+', default=[8, 16])
    p.add_argument('--stride', type=int, nargs='+', default=[1, 4])
    p.add_argument('--page', type=int, default=16)
    p.add_argument('--eps', type=float, default=.05)
    a = p.parse_args()
    models = {'ideal': None}
    if a.calibration:
        for tech in ('sram', 'reram'):
            models[tech] = VoltageLUT(a.calibration/tech/'lut.csv',
                sample_path=a.calibration/'holdout_voltages.csv', sample_cv=0., enforce_rails=True)
    rows = []
    for query, (q, k, v) in enumerate(load_trace(a.trace)):
        def save(tech, mode, bits, seg, stride, lut):
            result = evaluate(q, k, v, page=a.page, bits=bits, segment=seg,
                              stride=stride, mode=mode, eps=a.eps, seed=query, lut=lut)
            rows.append(dict(query=query, sensing=tech, mode=mode, bits=bits,
                             segment=seg, stride=stride, **result))
        for mode in ('oracle', 'box'):
            save('reference', mode, 1, a.segment[0], 1, None)
        for bits in a.bits:
            save('reference', 'digital_interval', bits, a.segment[0], 1, None)
            for tech, lut in models.items():
                for seg in a.segment:
                    for stride in a.stride:
                        for mode in ('full', 'selective'):
                            save(tech, mode, bits, seg, stride, lut)
        print(f'query {query}: {len(rows)} records', flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out/'sweep.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(queries=len({r['query'] for r in rows}), runs=len(rows),
                   violations=sum(r['violated'] for r in rows),
                   note='Development on the same captured workload; nominal voltage replay only.',
                   config={k: str(v) if isinstance(v, Path) else v for k,v in vars(a).items()})
    (a.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    if summary['violations']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
