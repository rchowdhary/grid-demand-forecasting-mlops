"""WP-03.2B.1 REVIEW DRAFT: unfitted scikit-learn model constructors.

Creating an estimator is not fitting or evaluating one. No genuine data
is accessed here. Controlled training and model selection are later gates.
"""

from __future__ import annotations

from math import isfinite

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_ridge_candidate(*, alpha: float) -> Pipeline:
    """Fit-time scaling occurs ONLY when a future caller invokes .fit()."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a nonnegative finite number")
    if not isfinite(float(alpha)) or alpha < 0:
        raise ValueError("alpha must be a nonnegative finite number")
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=float(alpha))),
        ]
    )


def make_hist_gradient_boosting_candidate(
    *,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    random_state: int = 0,
) -> HistGradientBoostingRegressor:
    """Disable implicit random early-stopping validation during backtesting."""
    if type(max_iter) is not int or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if type(max_leaf_nodes) is not int or max_leaf_nodes < 2:
        raise ValueError("max_leaf_nodes must be an integer >= 2")
    if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
        raise TypeError("learning_rate must be a positive finite number")
    if not isfinite(float(learning_rate)) or learning_rate <= 0:
        raise ValueError("learning_rate must be a positive finite number")
    if type(random_state) is not int:
        raise TypeError("random_state must be an integer")
    return HistGradientBoostingRegressor(
        max_iter=max_iter,
        learning_rate=float(learning_rate),
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
        early_stopping=False,
    )
