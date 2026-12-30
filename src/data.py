"""Loading and cleaning of the CarDekho used-car listings.

The raw file stores physical quantities as free text ("23.4 kmpl", "1248 CC",
"190Nm@ 2000rpm"). Every function here turns one of those strings into a
number the model can actually use, and each is written to survive junk input,
because roughly 3% of the rows contain it.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import KGM_TO_NM, OWNER_ORDER, RANDOM_STATE, RAW_CSV, REFERENCE_YEAR, TARGET

# No sign class on purpose: with "[-+]?" the hyphen in an rpm range like
# "1750-2750rpm" is read as a minus, the upper bound comes back negative and
# the midpoint silently collapses to the lower bound. None of these fields
# can legitimately be negative.
_LEADING_NUMBER = re.compile(r"\d*\.?\d+")


def _first_number(text: object) -> float:
    """Return the first number in a string, or NaN when there isn't one.

    Handles the ' bhp' and '0' entries in max_power that break a naive
    ``float(s.split()[0])``.
    """
    if pd.isna(text):
        return np.nan
    match = _LEADING_NUMBER.search(str(text).replace(",", ""))
    return float(match.group()) if match else np.nan


def parse_mileage(value: object) -> float:
    """Fuel economy in km per litre.

    CNG and LPG cars report 'km/kg' instead of 'kmpl'. The two units measure
    different things, so mixing them silently would teach the model that gas
    cars are unusually efficient. They are converted with the approximate
    density of CNG (~0.75 kg/l) to keep a single comparable scale.
    """
    if pd.isna(value):
        return np.nan
    number = _first_number(value)
    if np.isnan(number) or number <= 0:
        return np.nan
    if "km/kg" in str(value).lower():
        return number * 0.75
    return number


def parse_torque(value: object) -> tuple[float, float]:
    """Split the torque string into (newton-metres, rpm at peak torque).

    The column is the messiest in the dataset - all of these appear:
        '190Nm@ 2000rpm'   '12.7@ 2,700(kgm@ rpm)'   '22.4 kgm at 1750-2750rpm'
    Two units (Nm and kgm) and rpm given as either a point or a range.
    """
    if pd.isna(value):
        return np.nan, np.nan

    text = str(value).lower().replace(",", "")
    numbers = [float(n) for n in _LEADING_NUMBER.findall(text)]
    if not numbers:
        return np.nan, np.nan

    torque = numbers[0]

    # The '(kgm@ rpm)' suffix is not trustworthy: '12.7@ 2700(kgm@ rpm)' really
    # is 12.7 kgm, but '145@ 4100(kgm@ rpm)' is a Maruti SX4, whose torque is
    # 145 *Nm*. Magnitude is the reliable discriminator - no car in this fleet
    # makes 50 kgm (490 Nm), and none makes only 50 Nm.
    if "kgm" in text and "nm" not in text.split("kgm")[0] and torque < 50:
        torque *= KGM_TO_NM

    # Anything above 100 in the remaining numbers is an rpm figure. When a range
    # like '1750-2750rpm' is given, the midpoint is the honest summary.
    rpms = [n for n in numbers[1:] if n > 100]
    rpm = float(np.mean(rpms)) if rpms else np.nan

    # A handful of listings carry outright junk (a 796cc Maruti Zen claiming
    # 789 Nm). The strongest engine here is a 3.5 litre, so anything past
    # 700 Nm is a source error, not a supercar.
    if not 0 < torque < 700:
        torque = np.nan
    if rpm is not np.nan and not (0 < rpm < 10000):
        rpm = np.nan
    return torque, rpm


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV exactly as scraped, with no transformation."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame, drop_price_outliers: bool = True) -> pd.DataFrame:
    """Turn the raw listings into a modelling table.

    Every step below is a decision worth being able to defend in a review:
    dropping duplicates, parsing units, encoding owner as an ordinal, and
    trimming the long right tail of prices.
    """
    df = df.copy()

    # 1,202 rows are exact duplicates - the same listing scraped twice. Left in
    # place they leak between train and test and inflate every score.
    df = df.drop_duplicates().reset_index(drop=True)

    # The first token of the name is the manufacturer; the rest is a model name
    # too granular to encode (2,000+ values), so only the brand is kept.
    df["brand"] = df["name"].str.split().str[0].str.title()

    df["car_age"] = REFERENCE_YEAR - df["year"]

    df["mileage_kmpl"] = df["mileage"].apply(parse_mileage)
    df["engine_cc"] = df["engine"].apply(_first_number)
    df["max_power_bhp"] = df["max_power"].apply(_first_number)

    torque = df["torque"].apply(parse_torque)
    df["torque_nm"] = [t[0] for t in torque]
    df["torque_rpm"] = [t[1] for t in torque]

    df["owner_num"] = df["owner"].map(OWNER_ORDER)

    # A listed engine or power of zero is missing data wearing a number's
    # clothes. Marking it NaN lets the imputer handle it honestly.
    for col in ["engine_cc", "max_power_bhp"]:
        df.loc[df[col] <= 0, col] = np.nan

    # Three listings report 0.5-2.4 million km, which no road car survives.
    # Treated as typing errors rather than dropped, so the rest of the row
    # still contributes.
    df.loc[df["km_driven"] > 500_000, "km_driven"] = np.nan

    # Five "Test Drive Car" rows are priced like new cars and are not the
    # population we are predicting for.
    df = df[df["owner"] != "Test Drive Car"]

    # Two ratios that encode domain knowledge the raw columns only imply.
    # Specific output (bhp per litre) separates a strained 1.2 from a relaxed
    # 2.0 making the same power; annual mileage separates a 10-year-old car
    # driven gently from one thrashed as a taxi.
    df["power_per_litre"] = df["max_power_bhp"] / df["engine_cc"] * 1000
    df["km_per_year"] = df["km_driven"] / df["car_age"].clip(lower=1)

    df = df.dropna(subset=[TARGET])

    if drop_price_outliers:
        # The top 0.5% runs to 1 crore - luxury cars the feature set cannot
        # explain. Trimming them is a modelling choice, recorded here so it can
        # be turned off and measured.
        upper = df[TARGET].quantile(0.995)
        df = df[df[TARGET] <= upper]

    return df.reset_index(drop=True)


def load_clean(path=RAW_CSV, **kwargs) -> pd.DataFrame:
    """Convenience wrapper: read the raw file and clean it in one call."""
    return clean(load_raw(path), **kwargs)


def train_test_split_df(df: pd.DataFrame, test_size: float, random_state: int = RANDOM_STATE):
    """Split into X/y train and test frames.

    The split happens before any imputing or encoding: those steps live inside
    the pipeline so the test set never influences them.
    """
    from sklearn.model_selection import train_test_split

    from .config import FEATURES

    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
