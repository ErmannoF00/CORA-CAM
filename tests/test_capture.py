import numpy as np
import pytest
from coracam.capture import verify_attention


def test_native_attention_check():
    q = np.array([[1., 0.], [0., 1.]])
    k = np.array([[1., 0.], [0., 1.]])
    p = np.exp(1 / np.sqrt(2))
    native = np.array([[1., 0.], [1 / (1 + p), p / (1 + p)]])
    assert verify_attention(q, k, [0, 1], native) < 1e-12
    with pytest.raises(AssertionError):
        verify_attention(q, k, [0, 1], native[:, ::-1])
