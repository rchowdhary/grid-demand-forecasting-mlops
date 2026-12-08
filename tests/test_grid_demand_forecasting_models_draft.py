"""DRAFT constructor-only tests; NOT executed under WP-03.2B.1."""

import pytest

from grid_demand.forecasting_models import (
    make_hist_gradient_boosting_candidate,
    make_ridge_candidate,
)


def test_ridge_candidate_is_unfitted_scaling_pipeline():
    model = make_ridge_candidate(alpha=1.0)
    assert [name for name, _ in model.steps] == ["scaler", "regressor"]
    assert model.named_steps["regressor"].alpha == 1.0
    assert not hasattr(model.named_steps["scaler"], "mean_")


def test_boosting_disables_implicit_random_early_stopping():
    model = make_hist_gradient_boosting_candidate(
        max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=0
    )
    assert model.early_stopping is False
    assert not hasattr(model, "n_iter_")


def test_invalid_model_parameters_rejected():
    with pytest.raises(ValueError):
        make_ridge_candidate(alpha=-1)
    with pytest.raises(ValueError):
        make_hist_gradient_boosting_candidate(
            max_iter=0, learning_rate=0.1, max_leaf_nodes=15
        )
