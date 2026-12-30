"""Streamlit front end for the used car price model.

    streamlit run app/streamlit_app.py

The app deliberately imports the same ``src`` modules the training script uses.
Rebuilding the feature logic here - a second copy of the age calculation, a
second owner mapping - is how train/serve skew starts: the model would be fed
columns that no longer mean what they meant during training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import sklearn
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES, METRICS_PATH, MODEL_PATH, OWNER_ORDER, REFERENCE_YEAR
from src.data import load_clean

st.set_page_config(page_title="Used Car Price Estimator", page_icon="🚗", layout="wide")


@st.cache_resource
def get_model():
    """Load the trained pipeline. Returns ``(model, error_message)``.

    A pickled scikit-learn pipeline is tied to the library version that wrote
    it: loading a 1.5-era artifact under 1.7 dies on a private class that no
    longer exists, and the raw AttributeError says nothing useful. Translating
    it into the actual instruction - retrain in this environment - is the
    difference between a confusing stack trace and a fixable problem.
    """
    if not MODEL_PATH.exists():
        return None, "No trained model found. Run `python main.py train --tune` first."
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, (
            f"**Could not load the saved model** — `{type(exc).__name__}: {exc}`\n\n"
            f"This almost always means the model was trained with a different "
            f"scikit-learn version than the one running now "
            f"(**{sklearn.__version__}**). Retrain in *this* environment:\n\n"
            "```bash\npython main.py train --tune\n```"
        )


@st.cache_data
def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def get_reference_data() -> pd.DataFrame:
    """The cleaned training listings, used to seed sensible defaults."""
    return load_clean()


model, model_error = get_model()
metrics = get_metrics()

if model is None:
    st.error(model_error)
    st.stop()

# Loaded fine, but a version drift is still worth flagging: pickles can load
# under a nearby version and behave subtly differently rather than failing loudly.
_trained_with = metrics.get("sklearn_version")
if _trained_with and _trained_with != sklearn.__version__:
    st.warning(
        f"This model was trained with scikit-learn {_trained_with} but "
        f"{sklearn.__version__} is running. Predictions may differ from the "
        "reported scores — retrain with `python main.py train --tune`."
    )

data = get_reference_data()

st.title("🚗 Used Car Price Estimator")
st.caption(
    "Predicts the resale price of an Indian used car from its specification. "
    "Trained on 6,886 CarDekho listings."
)

if metrics:
    test = metrics.get("test", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", metrics.get("label", "-"))
    c2.metric("Test R²", f"{test.get('r2', 0):.3f}")
    c3.metric("Typical error", f"{test.get('mape', 0):.1f}%")
    c4.metric("Median abs. error", f"Rs {test.get('mae', 0):,.0f}")

st.divider()

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Car details")
    brands = sorted(data["brand"].unique())
    brand = st.selectbox("Brand", brands, index=brands.index("Maruti") if "Maruti" in brands else 0)

    year = st.slider("Year of manufacture", 1994, REFERENCE_YEAR, 2016)
    km_driven = st.number_input(
        "Kilometres driven", min_value=0, max_value=500_000, value=50_000, step=5_000
    )
    owner = st.selectbox("Ownership", [o for o in OWNER_ORDER if o != "Test Drive Car"])
    fuel = st.selectbox("Fuel", sorted(data["fuel"].unique()))
    transmission = st.selectbox("Transmission", sorted(data["transmission"].unique()))
    seller_type = st.selectbox("Seller type", sorted(data["seller_type"].unique()))

with right:
    st.subheader("Specification")
    # Defaults are the brand's own medians, so switching brand moves the
    # sliders somewhere plausible instead of leaving a Maruti-sized engine
    # under a BMW badge.
    brand_rows = data[data["brand"] == brand]
    ref = brand_rows if len(brand_rows) >= 20 else data

    engine_cc = st.slider("Engine (cc)", 600, 3500, int(ref["engine_cc"].median()), step=50)
    max_power_bhp = st.slider(
        "Max power (bhp)", 30.0, 300.0, float(round(ref["max_power_bhp"].median(), 1)), step=1.0
    )
    mileage_kmpl = st.slider(
        "Mileage (kmpl)", 5.0, 35.0, float(round(ref["mileage_kmpl"].median(), 1)), step=0.1
    )
    torque_nm = st.slider("Torque (Nm)", 40.0, 700.0, float(round(ref["torque_nm"].median(), 1)), step=5.0)
    torque_rpm = st.slider("Peak torque (rpm)", 800, 6000, int(ref["torque_rpm"].median()), step=100)
    seats = st.select_slider("Seats", [2, 4, 5, 6, 7, 8, 9, 10], value=5)

car_age = REFERENCE_YEAR - year
row = pd.DataFrame(
    [
        {
            "car_age": car_age,
            "km_driven": km_driven,
            "mileage_kmpl": mileage_kmpl,
            "engine_cc": engine_cc,
            "max_power_bhp": max_power_bhp,
            "torque_nm": torque_nm,
            "torque_rpm": torque_rpm,
            "seats": seats,
            "owner_num": OWNER_ORDER[owner],
            # Recomputed with the same formulas as src/data.py - see module docstring.
            "power_per_litre": max_power_bhp / engine_cc * 1000,
            "km_per_year": km_driven / max(car_age, 1),
            "brand": brand,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
        }
    ]
)[FEATURES]

st.divider()

prediction = float(model.predict(row)[0])
mape = metrics.get("test", {}).get("mape", 0) / 100

st.subheader("Estimated price")
pc1, pc2 = st.columns([1, 2])
pc1.metric("Prediction", f"Rs {prediction:,.0f}")
if mape:
    # A point estimate invites false confidence. The band is the model's own
    # typical percentage error, so the number is presented with its uncertainty.
    pc2.metric(
        "Likely range",
        f"Rs {prediction * (1 - mape):,.0f} - Rs {prediction * (1 + mape):,.0f}",
        help=f"Based on the model's typical test error of {mape * 100:.1f}%",
    )

comparable = data[
    (data["brand"] == brand)
    & (data["car_age"].between(car_age - 2, car_age + 2))
    & (data["fuel"] == fuel)
]
if len(comparable) >= 5:
    st.caption(
        f"For reference, {len(comparable)} similar listings "
        f"({brand}, {fuel}, {car_age - 2}-{car_age + 2} years old) "
        f"sold between Rs {comparable['selling_price'].quantile(0.1):,.0f} "
        f"and Rs {comparable['selling_price'].quantile(0.9):,.0f}, "
        f"median Rs {comparable['selling_price'].median():,.0f}."
    )

with st.expander("What the model looks at"):
    st.write(
        "The prediction comes from a gradient-boosted tree ensemble trained on "
        "`log(price)`. Power, age and kilometres driven carry most of the signal; "
        "brand shifts the baseline. See `reports/figures/feature_importance.png`."
    )
    st.dataframe(row.T.rename(columns={0: "value"}).astype(str), width="stretch")
