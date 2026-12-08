import numpy as np
import pytest

from coracam.experiment import synthetic
from coracam.sensing import Counters, ThresholdCAM
from coracam.weighted import QueryBound, WeightedIndex, run_weighted


@pytest.mark.parametrize('bits', [1, 3, 4])
@pytest.mark.parametrize('guard', [0, 2])
def test_upper_bounds(bits, guard):
    q, k, _ = synthetic(73, 31, 19, 'spiked')
    qb = QueryBound(q, WeightedIndex(k, bits, 8))
    cam = ThresholdCAM(8, 2, guard)
    c = Counters()
    prev = qb.upper()
    truth = k @ q / np.sqrt(q.size)
    assert np.all(prev >= truth - 1e-9)
    for j in reversed(range(bits)):
        qb.refine(j, np.arange(len(k)), cam, c)
        upper = qb.upper()
        assert np.all(upper >= truth - 1e-9)
        assert np.all(upper <= prev + 1e-9)
        prev = upper
    assert c.refined_stages == bits
    assert c.digital_bits == len(k) * len(q) * bits


@pytest.mark.parametrize('regime', ['diffuse', 'spiked', 'bipolar'])
@pytest.mark.parametrize('policy', ['all', 'adaptive'])
def test_retrieval(regime, policy):
    q, k, v = synthetic(101, 31, 9, regime)
    r = run_weighted(q, k, v, bits=3, segment=8, page=8, eps=.08,
                     stride=2, guard=1, policy=policy)
    assert not r['violated']
    assert r['omitted'] <= r['bound'] + 1e-9 <= .08000001
    assert len(set(r['pages'])) == len(r['pages'])
    assert r['tokens'] == sum(min(8, len(k) - p * 8) for p in r['pages'])


def test_constant_query_exact_quantized_bound():
    q = np.ones(16)
    k = np.array([np.ones(16), -np.ones(16)])
    qb = QueryBound(q, WeightedIndex(k, 1, 8))
    qb.refine(0, np.arange(2), ThresholdCAM(8, 1), Counters())
    np.testing.assert_allclose(qb.upper(), k @ q / 4, atol=1e-9)
