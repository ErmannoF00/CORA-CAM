import numpy as np
import pytest
from coracam.interval import evaluate


@pytest.mark.parametrize('bits,segment,stride', [(1, 4, 1), (2, 8, 2), (4, 16, 4)])
@pytest.mark.parametrize('mode', ['full', 'selective', 'digital_interval', 'box', 'oracle'])
def test_interval_certificate(bits, segment, stride, mode):
    rng = np.random.default_rng(42)
    q = rng.normal(size=16)
    k = rng.normal(size=(49, 16))
    k[:8] += 4*q
    k[:, 0] = 2.0  # Zero-width coordinate interval.
    v = rng.normal(size=(49, 16))
    result = evaluate(q, k, v, page=8, bits=bits, segment=segment,
                      stride=stride, mode=mode, eps=.05)
    assert not result['violated']
    assert result['omitted'] <= result['bound'] + 1e-8
    assert result['bound'] <= .05 + 1e-8
    assert result['error'] <= result['error_bound'] + 1e-8


def test_full_refinement_operation_count():
    rng = np.random.default_rng(5)
    q, k, v = rng.normal(size=16), rng.normal(size=(17, 16)), rng.normal(size=(17, 16))
    r = evaluate(q, k, v, page=8, bits=4, segment=8, stride=2)
    assert r['row_senses'] == 17 * 4 * 2 * 4
    assert r['distance_samples'] == 17 * 4 * 2
    assert r['index_bytes'] == 3 * 16 * 8 + 17 * 16 * 4 // 8


def test_zero_query_and_constant_page():
    q, k, v = np.zeros(16), np.ones((17, 16)), np.ones((17, 16))
    r = evaluate(q, k, v, page=8, bits=4, segment=8, stride=1, mode='selective')
    assert not r['violated']
    assert r['error'] < 1e-10
