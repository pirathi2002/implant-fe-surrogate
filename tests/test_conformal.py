import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from implantfe import explore  # noqa: E402
from implantfe import surrogate as sg  # noqa: E402


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 100, dtype=float)  # n = 99
    # ceil((99+1)*0.9) = 90th smallest
    assert sg.conformal_quantile(s, 0.1) == 90.0
    assert np.isinf(sg.conformal_quantile(np.arange(5.0), 0.1))


def test_split_conformal_marginal_coverage():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(300):
        s_cal = np.abs(rng.standard_normal(200))
        s_test = np.abs(rng.standard_normal(200))
        covs.append((s_test <= sg.conformal_quantile(s_cal, 0.1)).mean())
    assert 0.89 <= np.mean(covs) <= 0.92


def test_pareto_mask_two_objectives():
    F = np.array([[1, 5], [2, 3], [3, 4], [4, 1], [5, 1]], float)
    assert explore.pareto_mask(F).tolist() == [True, True, False, True, False]
