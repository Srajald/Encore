import numpy as np
import pytest

from encore_py.eval.metrics import Ranked, Targets, evaluate


def test_hand_computed_case():
    ranked = Ranked(np.array([1, 2, 3]), np.array([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]]))
    # Listener 1 hits ranks 2 and 4; a repeat play lengthens the target list.
    # Listener 2 has one target, found at rank 1. Listener 3 has no targets.
    targets = Targets(np.array([1, 2]), [np.array([11, 13, 13, 99]), np.array([20])])
    result = evaluate(ranked, targets, num_items=100, ks=(2, 4))

    assert result["recall@2"] == pytest.approx((1 / 2 + 1 / 1) / 2)
    assert result["recall@4"] == pytest.approx((2 / 4 + 1 / 1) / 2)
    d = 1 / np.log2(np.arange(2, 6))
    assert result["ndcg@2"] == pytest.approx((d[1] / (d[0] + d[1]) + 1) / 2)
    assert result["ndcg@4"] == pytest.approx(((d[1] + d[3]) / d.sum() + 1) / 2)
    assert result["coverage@2"] == pytest.approx(6 / 100)


def test_padding_is_never_a_hit_or_a_covered_track():
    ranked = Ranked(np.array([1]), np.array([[5, -1, -1]]))
    result = evaluate(ranked, Targets(np.array([1]), [np.array([5, 6])]), num_items=10, ks=(3,))
    assert result["recall@3"] == pytest.approx(1 / 2)
    assert result["coverage@3"] == pytest.approx(1 / 10)


def test_missing_ranked_listener_is_an_error():
    ranked = Ranked(np.array([1]), np.array([[5]]))
    with pytest.raises(ValueError):
        evaluate(ranked, Targets(np.array([2]), [np.array([5])]), num_items=10, ks=(1,))
