"""One-sided score bounds using exact query magnitudes and key bit planes."""

import numpy as np

from .bounds import attention, encode, fraction, histogram_bound, logsumexp
from .controller import Payload
from .sensing import Counters, ThresholdCAM


class WeightedIndex:
    def __init__(self, keys, bits, segment):
        if segment < 1:
            raise ValueError('segment must be positive')
        self.encoding = encode(keys, bits)
        self.segment = segment
        self.slices = [slice(i, min(i + segment, keys.shape[1]))
                       for i in range(0, keys.shape[1], segment)]
        residual = keys - self.encoding.approx
        self.residual_norm = np.stack(
            [np.linalg.norm(residual[:, s], axis=1) for s in self.slices], axis=1
        )
        self.key_norm = np.linalg.norm(keys, axis=1)

    @property
    def index_bytes(self):
        n, b, d = self.encoding.planes.shape
        # Packed bits plus FP32 scale, norm and one residual norm per segment.
        return (n * b * d + 7) // 8 + n * (8 + 4 * len(self.slices))


class QueryBound:
    def __init__(self, query, index):
        self.query = query
        self.index = index
        self.sign = query >= 0
        self.prefix = [np.r_[0., np.cumsum(np.sort(np.abs(query[s])))]
                       for s in index.slices]
        self.residual = index.residual_norm @ np.array(
            [np.linalg.norm(query[s]) for s in index.slices]
        )
        self.cap = np.linalg.norm(query) * index.key_norm
        n, b, _ = index.encoding.planes.shape
        self.weighted_loss = np.zeros(n)
        self.max_dot = np.abs(query).sum() * ((1 << b) - 1)
        self.evaluated = set()

    def upper(self):
        upper = self.index.encoding.scale * (self.max_dot - 2 * self.weighted_loss)
        return np.minimum(upper + self.residual, self.cap) / np.sqrt(len(self.query)) + 1e-10

    def refine(self, plane, rows, cam, counters):
        if plane in self.evaluated:
            raise ValueError('bit plane already evaluated')
        for s, prefix in zip(self.index.slices, self.prefix):
            h = cam.compare(self.sign[s], self.index.encoding.planes[rows, plane, s],
                            rows, counters)
            if np.any((h < 0) | (h >= len(prefix))):
                raise ValueError('invalid distance lower bound')
            self.weighted_loss[rows] += (1 << plane) * prefix[h]
        self.evaluated.add(plane)
        counters.refined_stages += 1


def run_weighted(q, k, v, *, bits=3, segment=16, stride=2, guard=0,
                 page=16, eps=.05, seed=1, policy='all', bucket=.5, lut=None):
    """Fetch whole pages using upper mass; refine each key plane at most once."""
    q, k, v = (np.asarray(a, dtype=np.float64) for a in (q, k, v))
    if q.ndim != 1 or k.ndim != 2 or v.ndim != 2 or k.shape != (len(v), len(q)) or not len(k):
        raise ValueError('invalid tensor shapes')
    if not all(np.isfinite(a).all() for a in (q, k, v)):
        raise ValueError('nonfinite attention input')
    if policy not in ('all', 'adaptive') or not 0 < eps < 1 or page < 1:
        raise ValueError('invalid policy, tolerance or page size')
    index = WeightedIndex(k, bits, segment)
    qb = QueryBound(q, index)
    cam = ThresholdCAM(segment, stride, guard, seed, lut=lut)
    c = Counters()
    live = np.ones(len(k), dtype=bool)
    store = Payload(k, v, page)
    seen_s, seen_v, events = [], [], []
    zs = -np.inf
    plane = bits - 1
    previous_gain = None

    def certificate():
        u = qb.upper()
        z, _ = histogram_bound(u[live], bucket)
        c.histogram_rows += int(live.sum())
        c.histogram_reductions += 1
        return u, z

    u, z = certificate()
    minimum_upper = u.copy()
    while live.any() and fraction(z, zs) > eps:
        rows = np.flatnonzero(live)
        refine = plane >= 0 and (
            policy == 'all' or plane == bits - 1 or
            (previous_gain is not None and previous_gain > .15) or
            (events and events[-1]['action'] == 'fetch' and len(store.reads) % 4 == 0)
        )
        if refine:
            old = z
            qb.refine(plane, rows, cam, c)
            plane -= 1
            u, z = certificate()
            minimum_upper[rows] = np.minimum(minimum_upper[rows], u[rows])
            previous_gain = max(0., old - z)
            events.append({'action': 'refine', 'plane': plane + 1,
                           'remaining': len(rows), 'bound': fraction(z, zs)})
            continue
        rounded = np.ceil(u[rows] / bucket) * bucket
        pids = rows // page
        # Page masses evaluated in the log domain.
        maxima = np.full((len(k) + page - 1) // page, -np.inf)
        np.maximum.at(maxima, pids, rounded)
        sums = np.bincount(pids, weights=np.exp(rounded - maxima[pids]), minlength=len(maxima))
        masses = np.full_like(maxima, -np.inf)
        present = sums > 0
        masses[present] = maxima[present] + np.log(sums[present])
        c.page_reduction_rows += len(rows)
        c.page_reductions += 1
        best = int(np.argmax(masses))
        take, keys, vals = store.fetch(best)
        if not live[take].all():
            raise AssertionError('duplicate page')
        live[take] = False
        seen_s.extend(keys @ q / np.sqrt(q.size))
        seen_v.extend(vals)
        c.fetched_pages += 1
        zs = logsumexp(seen_s)
        u, z = certificate()
        events.append({'action': 'fetch', 'page': best, 'bound': fraction(z, zs)})
    cert = fraction(z, zs)
    dense, weights, logits = attention(q, k, v)
    out = np.exp(np.asarray(seen_s) - zs) @ np.asarray(seen_v)
    omitted = float(weights[live].sum())
    error = float(np.linalg.norm(dense - out))
    error_bound = 2 * np.linalg.norm(v, axis=1).max() * cert
    # Check all remaining logits, not only the aggregate stopping decision.
    unsafe = bool(np.any(minimum_upper < logits - 1e-8))
    return dict(bound=cert, omitted=omitted, error=error, error_bound=error_bound,
                violated=unsafe or omitted > cert + 1e-8 or error > error_bound + 1e-8,
                pages=store.reads, tokens=int((~live).sum()), index_bytes=index.index_bytes,
                counters=vars(c), events=events)
