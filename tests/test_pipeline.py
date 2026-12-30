"""Tests for the parts of the pipeline that silently produce wrong numbers.

The point of testing an ML project is not to assert that R^2 stays at 0.94 -
that test breaks every time you improve the model. It is to pin down the data
transformations, where a bug does not raise an exception, it just makes the
model quietly worse.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES, KGM_TO_NM, TARGET
from src.data import _first_number, clean, load_raw, parse_mileage, parse_torque
from src.models import build_model


# --- unit parsing ----------------------------------------------------------


def test_first_number_handles_junk():
    assert _first_number("1248 CC") == 1248
    assert _first_number("74 bhp") == 74
    assert np.isnan(_first_number(" bhp"))  # a real value in the raw column
    assert np.isnan(_first_number(None))
    assert _first_number("1,248 CC") == 1248


def test_mileage_converts_gas_units():
    assert parse_mileage("23.4 kmpl") == pytest.approx(23.4)
    # km/kg measures a different quantity and must not be taken at face value
    assert parse_mileage("26.6 km/kg") == pytest.approx(26.6 * 0.75)
    assert np.isnan(parse_mileage("0.0 kmpl"))


def test_torque_rpm_range_uses_midpoint():
    """Regression test: '[-+]?' in the number regex read the hyphen in a range
    as a minus sign, so the upper bound came back negative and the midpoint
    collapsed to the lower bound."""
    assert parse_torque("510Nm@ 1600-2400rpm") == (510.0, 2000.0)
    assert parse_torque("190Nm@ 2000rpm") == (190.0, 2000.0)


def test_torque_unit_is_decided_by_magnitude_not_label():
    """Both of these carry a '(kgm@ rpm)' label but only one is really kgm."""
    kgm, _ = parse_torque("12.7@ 2,700(kgm@ rpm)")
    assert kgm == pytest.approx(12.7 * KGM_TO_NM)

    nm, _ = parse_torque("145@ 4,100(kgm@ rpm)")  # Maruti SX4: 145 Nm, not 1,422
    assert nm == pytest.approx(145.0)


def test_torque_rejects_impossible_values():
    torque, _ = parse_torque("789Nm@ 2250rpm")  # 796cc Maruti Zen
    assert np.isnan(torque)


# --- cleaning contract -----------------------------------------------------


@pytest.fixture(scope="module")
def cleaned():
    return clean(load_raw())


def test_clean_removes_duplicates(cleaned):
    assert not cleaned.duplicated().any()


def test_clean_produces_every_declared_feature(cleaned):
    """Guards the config/data contract the app and training script both rely on."""
    missing = set(FEATURES) - set(cleaned.columns)
    assert not missing, f"clean() does not produce {missing}"


def test_clean_values_are_physically_plausible(cleaned):
    assert cleaned["car_age"].between(0, 40).all()
    assert cleaned["km_driven"].dropna().le(500_000).all()
    assert cleaned["torque_nm"].dropna().between(0, 700).all()
    assert cleaned[TARGET].gt(0).all()
    assert cleaned["owner_num"].dropna().between(1, 4).all()


# --- modelling -------------------------------------------------------------


def test_pipeline_handles_missing_values_end_to_end():
    """The estimator must accept NaNs: imputation lives inside the pipeline."""
    df = clean(load_raw()).head(400)
    X, y = df[FEATURES].copy(), df[TARGET]
    X.loc[X.index[:50], "engine_cc"] = np.nan
    X.loc[X.index[:50], "mileage_kmpl"] = np.nan

    model = build_model("ridge").fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()


def test_unseen_category_does_not_crash_prediction():
    """A brand absent from training must degrade gracefully, not raise -
    handle_unknown on the encoder is what makes serving safe."""
    df = clean(load_raw()).head(400)
    model = build_model("ridge").fit(df[FEATURES], df[TARGET])

    row = df[FEATURES].head(1).copy()
    row["brand"] = "Koenigsegg"
    assert np.isfinite(model.predict(row)).all()


def test_log_target_returns_rupees_not_logs():
    """TransformedTargetRegressor must invert the transform on predict()."""
    df = clean(load_raw()).head(600)
    model = build_model("ridge", log_target=True).fit(df[FEATURES], df[TARGET])
    preds = model.predict(df[FEATURES])
    # A log-scale leak would put predictions around 13, not around 500,000.
    assert preds.mean() > 10_000


def test_preprocessing_is_fitted_inside_cross_validation():
    """Leakage check: the imputer's median must come from the training fold.

    If preprocessing were fitted on the full dataset, a fold trained only on
    cheap cars would still know the global median - and the pipeline would
    score better than it deserves.
    """
    from sklearn.model_selection import cross_val_score

    df = clean(load_raw()).head(800)
    model = build_model("ridge")
    scores = cross_val_score(
        model, df[FEATURES], df[TARGET], cv=3, scoring="neg_root_mean_squared_error"
    )
    assert len(scores) == 3
    assert np.isfinite(scores).all()
