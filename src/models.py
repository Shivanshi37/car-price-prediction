"""The model zoo and their search spaces.

Each entry pairs an estimator with whether it needs scaled inputs and with a
hyperparameter distribution for RandomizedSearchCV. Keeping them together stops
the classic mistake of tuning a tree model with a Ridge search space.
"""

from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor

from .config import RANDOM_STATE
from .features import build_preprocessor


# Search spaces are prefixed "model__" because the estimator sits inside a
# Pipeline step named "model".
# A note on n_jobs, which is a real performance trap rather than a detail.
# cross_val_score and RandomizedSearchCV are already given n_jobs=-1, so they
# run one fold per core. If the estimator ALSO asks for every core, the two
# layers multiply: 4 worker processes x 4 threads each = 16 threads competing
# for 4 cores. The result is heavy context switching and a search that runs
# several times slower than a single-threaded one. Parallelism belongs at the
# outer loop, where the work is embarrassingly parallel, so the estimators are
# pinned to one thread here.

MODEL_REGISTRY = {
    "dummy": {
        "estimator": DummyRegressor(strategy="median"),
        "scale": False,
        "params": {},
        "label": "Baseline (predict the median price)",
    },
    "linear": {
        "estimator": LinearRegression(),
        "scale": True,
        "params": {},
        "label": "Linear Regression",
    },
    "ridge": {
        "estimator": Ridge(random_state=RANDOM_STATE),
        "scale": True,
        "params": {"model__alpha": np.logspace(-2, 3, 30)},
        "label": "Ridge Regression",
    },
    "rf": {
        "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
        "scale": False,
        "params": {
            "model__n_estimators": [300, 500, 800],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_leaf": [1, 2, 4, 8],
            "model__max_features": ["sqrt", 0.4, 0.7, 1.0],
        },
        "label": "Random Forest",
    },
    "xgb": {
        "estimator": XGBRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            tree_method="hist",
            objective="reg:squarederror",
        ),
        "scale": False,
        "params": {
            "model__n_estimators": [400, 700, 1000],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__max_depth": [3, 5, 7, 9],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 6],
            "model__reg_lambda": [0.5, 1.0, 3.0],
        },
        "label": "XGBoost",
    },
    "lgbm": {
        "estimator": LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
        "scale": False,
        "params": {
            "model__n_estimators": [400, 700, 1000],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__num_leaves": [15, 31, 63, 127],
            "model__min_child_samples": [5, 20, 40],
            "model__subsample": [0.7, 0.9, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
        },
        "label": "LightGBM",
    },
}


def build_model(name: str, log_target: bool = True):
    """Return an unfitted estimator: preprocessing + model, target optionally logged.

    ``log_target`` wraps the whole thing in a TransformedTargetRegressor that
    fits on ``log1p(price)`` and predicts back through ``expm1``. Prices are
    right-skewed (skew ~2.7), so on the raw scale a squared-error model spends
    most of its capacity chasing a handful of expensive cars. Learning the log
    turns "wrong by 200,000 rupees" into "wrong by 40%", which is both the
    better-behaved objective and the one a buyer actually cares about.

    Doing it through this wrapper - rather than logging the column by hand - is
    what keeps ``predict()`` returning rupees, so every metric and the Streamlit
    app read in the original units with no manual back-transform to forget.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Choose from {sorted(MODEL_REGISTRY)}")

    spec = MODEL_REGISTRY[name]
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=spec["scale"])),
            ("model", spec["estimator"]),
        ]
    )

    if not log_target:
        return pipe

    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def param_grid(name: str, log_target: bool = True) -> dict:
    """Search space for ``name``, re-prefixed when the target wrapper is used."""
    params = MODEL_REGISTRY[name]["params"]
    if not log_target:
        return dict(params)
    # TransformedTargetRegressor nests the pipeline under "regressor__".
    return {f"regressor__{k}": v for k, v in params.items()}
