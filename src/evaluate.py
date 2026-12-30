"""Metrics and diagnostic plots for the regression models.

A single R^2 tells you almost nothing about where a price model fails. These
functions are built to answer the follow-up question a reviewer always asks:
*fails on which cars, and by how much in rupees?*
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

# Force a file-only backend when running headless - the training CLI and CI have
# no display. But do NOT clobber an already-active inline backend: importing this
# module from a notebook used to switch matplotlib to Agg, and every plot in every
# cell after that import silently rendered nothing. No error, just missing charts.
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import FIGURE_DIR

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """The four numbers reported for every model, all in rupees except R^2.

    MAPE is included because it is the metric a user of the app feels: being
    50,000 rupees wrong on a 3 lakh hatchback is a bad prediction, while the
    same error on a 30 lakh SUV is a good one. RMSE alone cannot tell those
    apart, which is exactly why both are here.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    """One-line human readable summary, rupees shown in thousands."""
    return (
        f"RMSE Rs {metrics['rmse']:>10,.0f} | "
        f"MAE Rs {metrics['mae']:>10,.0f} | "
        f"R2 {metrics['r2']:.4f} | "
        f"MAPE {metrics['mape']:.2f}%"
    )


def save_metrics(metrics: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2))


# --- plots -----------------------------------------------------------------


def _finish(fig, name: str, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_predicted_vs_actual(y_true, y_pred, outdir: Path = FIGURE_DIR) -> Path:
    """Scatter on log axes, because prices span two orders of magnitude."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.35, edgecolor="none")
    lims = [min(np.min(y_true), np.min(y_pred)), max(np.max(y_true), np.max(y_pred))]
    ax.plot(lims, lims, "r--", lw=1.5, label="perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual price (Rs, log scale)")
    ax.set_ylabel("Predicted price (Rs, log scale)")
    ax.set_title("Predicted vs actual selling price")
    ax.legend()
    return _finish(fig, "predicted_vs_actual.png", outdir)


def plot_residuals(y_true, y_pred, outdir: Path = FIGURE_DIR) -> Path:
    """Residuals as a percentage of the true price.

    Plotted in percent rather than rupees on purpose: in rupees the plot just
    shows that expensive cars have bigger errors, which is trivially true and
    hides whether the model is actually biased anywhere.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    pct_error = (y_pred - y_true) / y_true * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_true, pct_error, s=8, alpha=0.35, edgecolor="none")
    axes[0].axhline(0, color="r", ls="--", lw=1.5)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Actual price (Rs, log scale)")
    axes[0].set_ylabel("Error (% of actual)")
    axes[0].set_title("Residuals across the price range")

    axes[1].hist(np.clip(pct_error, -100, 100), bins=60, edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color="r", ls="--", lw=1.5)
    axes[1].set_xlabel("Error (% of actual, clipped to +/-100)")
    axes[1].set_ylabel("Listings")
    axes[1].set_title("Error distribution")
    return _finish(fig, "residuals.png", outdir)


def error_by_price_band(y_true, y_pred, bands: int = 5) -> pd.DataFrame:
    """Break the error down by price quantile.

    This is the table that shows a headline R^2 of 0.95 can still hide a model
    that is useless on cheap cars.
    """
    df = pd.DataFrame({"actual": np.asarray(y_true, float), "pred": np.asarray(y_pred, float)})
    df["band"] = pd.qcut(df["actual"], bands, precision=0)
    df["abs_err"] = (df["pred"] - df["actual"]).abs()
    df["pct_err"] = df["abs_err"] / df["actual"] * 100

    out = df.groupby("band", observed=True).agg(
        listings=("actual", "size"),
        median_price=("actual", "median"),
        mae=("abs_err", "mean"),
        mape=("pct_err", "mean"),
    )
    return out.round(1)


def plot_feature_importance(model, top_n: int = 20, outdir: Path = FIGURE_DIR) -> Path | None:
    """Bar chart of the fitted model's built-in importances.

    Note the caveat: impurity-based importance is biased toward high-cardinality
    features. It is a sanity check ("does the model think power and age matter?"),
    not an explanation - the churn project uses SHAP for that job.
    """
    pipe = getattr(model, "regressor_", model)
    estimator = pipe.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return None

    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(estimator.feature_importances_, index=names).nlargest(top_n)[::-1]

    fig, ax = plt.subplots(figsize=(7, max(4, 0.32 * len(imp))))
    ax.barh(imp.index, imp.values)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {len(imp)} features")
    return _finish(fig, "feature_importance.png", outdir)


def plot_model_comparison(results: pd.DataFrame, outdir: Path = FIGURE_DIR) -> Path:
    """Cross-validated RMSE per candidate model, lowest first."""
    df = results.sort_values("cv_rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(df))))
    ax.barh(df["label"], df["cv_rmse"], xerr=df.get("cv_rmse_std"), capsize=3)
    ax.set_xlabel("Cross-validated RMSE (Rs, lower is better)")
    ax.set_title("Model comparison")
    return _finish(fig, "model_comparison.png", outdir)
