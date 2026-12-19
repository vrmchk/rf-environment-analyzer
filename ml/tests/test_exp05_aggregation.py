import numpy as np
import torch

from rfea_core import accumulate, apply_stopping_rule
from rfea_ml.exp05_aggregation import (
    calibrated_probs,
    decide_adaptive,
    decide_fixed,
    outcome,
    scores,
    threshold_for_coverage,
)


def test_logsum_adaptive_matches_the_system_stopping_rule():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, size=(500, 20, 11))
    t_star, tau = 1.3, 0.95
    cls, sc = scores(calibrated_probs(z, t_star), "logsum")
    pred, answered, frames = decide_adaptive(cls, sc, tau, 20)

    ref = apply_stopping_rule(accumulate(torch.from_numpy(z), t_star), tau, 20)
    assert np.array_equal(answered, ~ref.unknown.numpy())
    assert np.array_equal(frames, ref.n_frames.numpy())
    assert np.array_equal(pred, ref.predicted_class.numpy())


def test_mean_rule_averages_probabilities():
    p = np.array([[[0.6, 0.4], [0.2, 0.8], [0.2, 0.8]]])
    cls, sc = scores(p, "mean")
    assert cls.tolist() == [[0, 1, 1]]
    assert np.allclose(sc, [[0.6, 0.6, 2 / 3]])


def test_vote_rule_uses_the_vote_margin_and_breaks_ties_by_mean_probability():
    p = np.array([[[0.9, 0.1], [0.4, 0.6], [0.3, 0.7]]])
    cls, sc = scores(p, "vote")
    # k=1: one vote for class 0; k=2: 1:1 tie, class 0 has the larger mean (0.65);
    # k=3: two votes for class 1 against one.
    assert cls.tolist() == [[0, 0, 1]]
    assert np.floor(sc).tolist() == [[1, 0, 1]]
    assert sc[0, 1] > 0  # the tie keeps a small positive score from the mean probability


def test_threshold_reaches_the_target_coverage():
    s = np.random.default_rng(1).random(10_000)
    for c in (0.5, 0.6, 0.8):
        assert abs((s >= threshold_for_coverage(s, c)).mean() - c) < 1e-3


def test_fixed_and_adaptive_decisions_and_their_costs():
    cls = np.array([[0, 0, 0], [1, 1, 1]])
    sc = np.array([[0.2, 0.9, 0.95], [0.1, 0.2, 0.3]])
    pred, ans, fr = decide_adaptive(cls, sc, 0.8, 3)
    assert ans.tolist() == [True, False] and fr.tolist() == [2, 3]
    pred, ans, fr = decide_fixed(cls, sc, 0.8, 1)
    assert ans.tolist() == [False, False] and fr.tolist() == [1, 1]

    o = outcome(
        pred=np.array([0, 1]),
        answered=np.array([True, False]),
        frames=np.array([2, 3]),
        y=np.array([0, 1]),
        mask=np.array([True, True]),
    )
    assert o["coverage"] == 0.5 and o["accuracy_answered"] == 1.0 and o["error_share"] == 0.0
    assert o["mean_frames"] == 2.5
