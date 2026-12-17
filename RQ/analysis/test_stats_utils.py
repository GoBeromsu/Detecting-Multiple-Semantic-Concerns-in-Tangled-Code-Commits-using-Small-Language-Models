import numpy as np
import pytest
from scipy.stats import wilcoxon

from RQ.analysis.stats_utils import N_LABELS, compute_pairwise_stats, hamming_errors


def test_n_labels_matches_commit_types():
    from utils.llms.constant import COMMIT_TYPES

    assert N_LABELS == len(COMMIT_TYPES)


def test_hamming_errors_recovers_counts():
    assert hamming_errors([0.0, 1 / 7, 2 / 7, 5 / 7, 1.0]).tolist() == [0, 1, 2, 5, 7]


def test_hamming_errors_rejects_run_averages():
    with pytest.raises(ValueError):
        hamming_errors([1 / 21])


def test_equal_error_differences_share_one_rank():
    # Each pair differs by exactly one wrong label, but the float differences do not
    # all compare equal, so a float-based test would rank them apart.
    # 5/7 - 4/7 comes out larger than 1/7 - 0, so every win of model a outranks every loss.
    a = np.array([5 / 7] * 4 + [0.0] * 2)
    b = np.array([4 / 7] * 4 + [1 / 7] * 2)
    assert len(set(np.abs(a - b).tolist())) == 2

    p_float = wilcoxon(a - b).pvalue
    p_int = wilcoxon(hamming_errors(a) - hamming_errors(b)).pvalue
    stats = compute_pairwise_stats(a, b)

    assert p_int != p_float
    assert stats["p_value"] == f"{p_int:.3f}"
