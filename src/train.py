"""Training entry point.

    python -m src.train                  # compare every model, keep the best
    python -m src.train --model lgbm     # train one
    python -m src.train --tune           # add randomised hyperparameter search
    python -m src.train --no-log-target  # measure what the log transform buys

Running it writes three things: the fitted pipeline (models/), a metrics JSON
next to it, and the diagnostic figures (reports/figures/).
"""

from __future__ import annotations

import argparse
import sys
import json
import time

import joblib
import numpy as np
import sklearn
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score

from . import config
from .data import load_clean, train_test_split_df
from .evaluate import (
    error_by_price_band,
    format_metrics,
    plot_feature_importance,
    plot_model_comparison,
    plot_predicted_vs_actual,
    plot_residuals,
    regression_metrics,
    save_metrics,
)
from .models import MODEL_REGISTRY, build_model, param_grid


def cross_validate_model(name: str, X, y, log_target: bool, folds: int) -> tuple[float, float]:
    """Mean and standard deviation of RMSE over K folds, in rupees.

    scikit-learn maximises its scoring functions, so RMSE arrives negated;
    flipping the sign back here keeps the rest of the code readable.
    """
    model = build_model(name, log_target=log_target)
    cv = KFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    return float(-scores.mean()), float(scores.std())


def tune(name: str, X, y, log_target: bool, n_iter: int, folds: int):
    """Randomised search over the model's registered space.

    Randomised rather than exhaustive: the XGBoost grid alone is 1,458
    combinations, and random sampling reaches a comparable optimum in a small
    fraction of the fits.
    """
    grid = param_grid(name, log_target=log_target)
    model = build_model(name, log_target=log_target)
    if not grid:
        return model.fit(X, y), {}

    cv = KFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        model,
        grid,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the used car price model")
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", *MODEL_REGISTRY],
        help="Model to train, or 'all' to compare and keep the best",
    )
    parser.add_argument("--tune", action="store_true", help="Run a randomised hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=30, help="Search iterations when tuning")
    parser.add_argument(
        "--no-log-target",
        action="store_true",
        help="Fit on raw rupees instead of log1p(price)",
    )
    parser.add_argument("--folds", type=int, default=config.CV_FOLDS)
    args = parser.parse_args()

    log_target = not args.no_log_target

    print("Loading data ...")
    df = load_clean()
    X_train, X_test, y_train, y_test = train_test_split_df(df, config.TEST_SIZE)
    print(f"  {len(df):,} listings -> {len(X_train):,} train / {len(X_test):,} test")
    print(f"  log target: {log_target}")

    candidates = list(MODEL_REGISTRY) if args.model == "all" else [args.model]

    # --- stage 1: cross-validate every candidate on the training set only ---
    print(f"\nCross-validating ({args.folds}-fold) ...")
    rows = []
    for name in candidates:
        started = time.perf_counter()
        rmse, std = cross_validate_model(name, X_train, y_train, log_target, args.folds)
        rows.append(
            {
                "model": name,
                "label": MODEL_REGISTRY[name]["label"],
                "cv_rmse": rmse,
                "cv_rmse_std": std,
                "seconds": time.perf_counter() - started,
            }
        )
        print(f"  {MODEL_REGISTRY[name]['label']:<34} RMSE Rs {rmse:>9,.0f} (+/- {std:,.0f})")

    results = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    best_name = results.iloc[0]["model"]
    print(f"\nBest on cross-validation: {MODEL_REGISTRY[best_name]['label']}")

    if len(results) > 1:
        plot_model_comparison(results)

    # --- stage 2: fit the winner, optionally tuned ---
    best_params: dict = {}
    if args.tune:
        print(f"Tuning {best_name} over {args.n_iter} sampled configurations ...")
        model, best_params = tune(best_name, X_train, y_train, log_target, args.n_iter, args.folds)
        if best_params:
            print("  best parameters:")
            for k, v in best_params.items():
                print(f"    {k.split('__')[-1]:<22} {v}")
    else:
        model = build_model(best_name, log_target=log_target).fit(X_train, y_train)

    # --- stage 3: the test set, touched exactly once ---
    train_metrics = regression_metrics(y_train, model.predict(X_train))
    test_metrics = regression_metrics(y_test, model.predict(X_test))

    print("\nTrain ", format_metrics(train_metrics))
    print("Test  ", format_metrics(test_metrics))

    gap = train_metrics["r2"] - test_metrics["r2"]
    if gap > 0.10:
        print(f"  note: train R2 exceeds test R2 by {gap:.3f} - the model is overfitting.")

    y_pred = model.predict(X_test)
    bands = error_by_price_band(y_test, y_pred)
    print("\nError by price band:")
    print(bands.to_string())

    plot_predicted_vs_actual(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_feature_importance(model)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)

    save_metrics(
        {
            # A pickled pipeline is tied to the scikit-learn version that
            # wrote it, so the artifact is only meaningful alongside this.
            "sklearn_version": sklearn.__version__,
            "python_version": sys.version.split()[0],
            "model": best_name,
            "label": MODEL_REGISTRY[best_name]["label"],
            "log_target": log_target,
            "tuned": args.tune,
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "cross_validation": results.drop(columns=["seconds"]).to_dict(orient="records"),
            "train": train_metrics,
            "test": test_metrics,
            "error_by_price_band": json.loads(bands.reset_index().astype(str).to_json(orient="records")),
        },
        config.METRICS_PATH,
    )

    print(f"\nSaved model   -> {config.MODEL_PATH.relative_to(config.ROOT)}")
    print(f"Saved metrics -> {config.METRICS_PATH.relative_to(config.ROOT)}")
    print(f"Saved figures -> {config.FIGURE_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
