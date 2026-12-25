"""One repeat of the modelling pipeline on synthetic data."""
import numpy as np
import pytest

from pasc.modeling.pipeline import (
    balance_training_set, fit_median_imputer, prevalence_filter, run_single_iteration,
)


def test_balancing_keeps_every_case_and_matches_controls():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = (rng.random(500) < 0.1).astype(int)
    Xb, yb = balance_training_set(X, y, random_state=1)
    assert yb.sum() == y.sum()
    assert (yb == 0).sum() == y.sum()


def test_prevalence_filter_drops_rare_binaries_but_keeps_forced_and_continuous():
    X = np.zeros((200, 3))
    X[:1, 0] = 1                      # binary, 0.5 % prevalence -> dropped
    X[:1, 1] = 1                      # same, but forced -> kept
    X[:, 2] = np.arange(200) / 10.0   # continuous -> kept
    kept_idx, kept, n_dropped = prevalence_filter(X, ["rare", "rare_forced", "cont"],
                                                  min_prev=0.01, forced_features=["rare_forced"])
    assert kept == ["rare_forced", "cont"] and n_dropped == 1 and kept_idx == [1, 2]


def test_empty_training_columns_are_dropped_and_imputation_keeps_every_column():
    X = np.array([[1.0, np.nan, np.nan, 4.0], [3.0, np.nan, np.nan, np.nan], [np.nan, np.nan, 7.0, 6.0]])
    kept_idx, kept, n_dropped = prevalence_filter(X, ["a", "empty_forced", "b", "c"], forced_features=["empty_forced"])
    assert kept == ["a", "b", "c"] and kept_idx == [0, 2, 3] and n_dropped == 1
    _, filled = fit_median_imputer(X[:, kept_idx])
    assert filled[:, 0].tolist() == [1, 3, 2] and filled[:, 2].tolist() == [4, 5, 6]
    _, filled = fit_median_imputer(X)                      # even an empty column keeps its place
    assert filled.shape == X.shape and filled[0, 3] == 4 and not np.isnan(filled).any()


def test_a_column_empty_in_the_training_sample_does_not_shift_the_names():
    rng = np.random.default_rng(1)
    n = 600
    y = (rng.random(n) < 0.25).astype(int)
    signal = y + rng.normal(scale=0.3, size=n)
    signal[rng.random(n) < 0.2] = np.nan
    X = np.column_stack([np.full(n, np.nan), rng.normal(size=n), signal, rng.normal(size=n)])
    out = run_single_iteration(
        X, y, ["empty", "noise_1", "signal", "noise_2"], iteration=0, model_type="RF", cohort_name="test",
        random_state_base=42, boruta_max_iter=10, boruta_n_estimators=50, compute_shap=False,
        forced_features=[], boruta_perc=97)
    assert "signal" in out.selected_features and "empty" not in out.selected_features and out.auroc > 0.9


@pytest.mark.slow
def test_single_iteration_is_seeded_and_reproducible():
    rng = np.random.default_rng(42)
    n, p = 600, 8
    X = rng.normal(size=(n, p))
    X[:, 4:] = (rng.random((n, p - 4)) < 0.3).astype(float)
    logit = 1.5 * X[:, 0] - 1.0 * X[:, 5] - 2.5
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    names = [f"f_{i}" for i in range(p)]

    def run():
        return run_single_iteration(
            X, y, names, iteration=1, model_type="RF", cohort_name="test",
            random_state_base=42, boruta_max_iter=10, boruta_n_estimators=50,
            compute_shap=True, forced_features=["f_7"], boruta_perc=97,
        )

    a, b = run(), run()
    assert a.seed == 42 + 1000
    assert 0.5 < a.auroc <= 1.0
    assert a.auroc == b.auroc and a.auprc == b.auprc
    assert a.selected_features == b.selected_features
    assert "f_7" in a.selected_features
    assert a.shap_values is not None and a.shap_values.shape[1] == len(a.shap_feature_names)
