"""The preprocessing half of the pipeline.

Everything that learns something from the data - the median used for imputing,
the categories seen by the encoder, the mean and standard deviation used for
scaling - is defined here as a transformer rather than applied to the dataframe
directly. That is the whole point: when these steps sit inside a Pipeline,
cross-validation refits them on each training fold, so a fold's validation rows
can never influence its own preprocessing. Imputing before splitting is the
single most common way a beginner's regression score comes out too good.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Assemble the column-wise preprocessing.

    Parameters
    ----------
    scale_numeric:
        Standardise the numeric columns. Required for the linear models -
        Ridge's penalty is applied to coefficients, so without scaling the
        column measured in hundreds of thousands (km_driven) is punished far
        harder than the one measured in single digits (car_age). Tree models
        split on order alone and are indifferent, so it is left off for them.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    numeric = Pipeline(numeric_steps)

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore" matters at serving time: a brand that
            # never appeared in training becomes all-zeros instead of raising.
            # min_frequency folds the one-off brands into a shared "rare"
            # column rather than giving each its own near-empty dimension.
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    """Column names after encoding - needed to label feature importances."""
    return list(fitted_preprocessor.get_feature_names_out())
