import numpy as np

from src.stats import agreement, bootstrap_ci, holm, icc_2_1, paired


def test_icc_shrout_fleiss_example():
    # Shrout and Fleiss (1979), Table 2: ICC(2,1) = 0.29
    data = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    assert round(icc_2_1(data), 2) == 0.29


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_paired_and_bootstrap():
    rng = np.random.default_rng(0)
    a = rng.normal(2.0, 0.5, 200)
    b = a + 0.3 + rng.normal(0, 0.1, 200)
    r = paired(a, b)
    assert r["p"] < 1e-10 and r["ci_low"] < r["diff"] < r["ci_high"] < 0
    lo, hi = bootstrap_ci(np.zeros(10))
    assert lo == hi == 0


def test_agreement_of_identical_values():
    x = np.linspace(60, 340, 50)
    r = agreement(x, x)
    assert r["bias"] == 0 and r["mae"] == 0 and r["within_5mm"] == 1 and round(r["icc_2_1"], 6) == 1
