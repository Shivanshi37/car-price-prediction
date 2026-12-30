"""Central configuration: paths, column groups and modelling constants.

Keeping these in one place means a notebook, the training CLI and the
Streamlit app all agree on what a "feature" is. That agreement is what
stops train/serve skew.
"""

from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "cars.csv"
PROCESSED_CSV = DATA_DIR / "processed" / "cars_clean.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "car_price_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
FIGURE_DIR = ROOT / "reports" / "figures"

# --- reproducibility -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# The dataset was scraped in 2020; car age is measured against that year so the
# feature keeps its meaning no matter when the code is re-run.
REFERENCE_YEAR = 2020

TARGET = "selling_price"

# --- feature groups --------------------------------------------------------
NUMERIC_FEATURES = [
    "car_age",
    "km_driven",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "torque_nm",
    "torque_rpm",
    "seats",
    "owner_num",
    "power_per_litre",
    "km_per_year",
]

CATEGORICAL_FEATURES = [
    "brand",
    "fuel",
    "seller_type",
    "transmission",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# "First Owner" -> 1 is a genuine ordering, so it is encoded as a number
# rather than one-hot: fewer columns and the model can use the monotonic trend.
OWNER_ORDER = {
    "Test Drive Car": 0,
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
}

KGM_TO_NM = 9.80665
