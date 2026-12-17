import numpy as np
from scipy.stats import wilcoxon

from RQ.analysis.stats_utils import compute_pairwise_stats


def test_equal_error_differences_share_one_rank():
    # Every pair differs by one wrong label, but 5/7 - 4/7 comes out larger than 1/7 - 0,
    # so a float-based test would rank every win of model a above every loss.
    a = np.array([5 / 7] * 4 + [0.0] * 2)
    b = np.array([4 / 7] * 4 + [1 / 7] * 2)
    assert len(set(np.abs(a - b).tolist())) == 2

    p_int = wilcoxon([1] * 4 + [-1] * 2).pvalue
    assert p_int != wilcoxon(a - b).pvalue
    assert compute_pairwise_stats(a, b)["p_value"] == f"{p_int:.3f}"
