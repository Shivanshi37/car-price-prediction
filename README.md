# 🚗 Used Car Price Prediction

**A supervised regression project** — predicting the resale price of Indian used
cars from 6,886 CarDekho listings, end to end: messy raw scrape → cleaned
features → tuned model → interactive app.

| | |
|---|---|
| **Task** | Regression (continuous target: selling price in ₹) |
| **Best model** | LightGBM on `log1p(price)`, tuned with `RandomizedSearchCV` |
| **Test R²** | **0.908** |
| **Test MAE** | **₹67,418** |
| **Typical error** | **16.3%** of the true price |
| **Baseline beaten** | Predicting the median gives RMSE ₹405,262 — the model gets ₹109,651 |

![Predicted vs actual](reports/figures/predicted_vs_actual.png)

---

## Quickstart

```bash
pip install -r requirements.txt

python main.py train --tune   # train, tune, evaluate, save everything
python main.py test           # 12 tests
python main.py app            # interactive price estimator
python main.py data           # regenerate data/processed/
```

Training writes the fitted pipeline to `models/`, all scores to
`models/metrics.json`, and the diagnostic charts to `reports/figures/`.

`main.py` is a thin pass-through, so `python main.py train --tune --n-iter 40`
and `python -m src.train --tune --n-iter 40` are equivalent.

---

## The problem

Used-car pricing is opaque. A seller wants to know what their car is worth; a
buyer wants to know if a listing is fair. Both need a price estimate from
observable specs — age, engine, power, kilometres, brand.

It is a **regression** problem because the target is continuous. That single
fact determines everything downstream: the metrics (RMSE / MAE / R² / MAPE, not
accuracy), the loss function, and the diagnostic that matters most — the
**residual plot**.

---

## The data, and what was wrong with it

8,128 listings scraped from CarDekho. The interesting work here was not the
model — it was that **every physical quantity is stored as free text**.

### Three bugs that never raise an exception

**1. The regex ate a minus sign.**
```python
_LEADING_NUMBER = re.compile(r"[-+]?\d*\.?\d+")   # looks harmless
parse("510Nm@ 1600-2400rpm")  # → numbers = [510, 1600, -2400]
```
The hyphen in the rpm *range* was read as a negative sign. The upper bound came
back as `-2400`, was filtered out as implausible, and the "midpoint" silently
became `1600`. Wrong number, no error, no warning. Dropping the sign class fixed
it — and there is now a regression test named after it.

**2. The unit label lies.**
```
"12.7@ 2,700(kgm@ rpm)"   → really is kgm  → 12.7 × 9.81 = 124.5 Nm  ✅
"145@ 4,100(kgm@ rpm)"    → same label, but this is a Maruti SX4, which
                             makes 145 Nm. Trusting the label gives 1,422 Nm.
```
Both strings carry `(kgm@ rpm)`. Only one is actually in kgm. **Magnitude is the
reliable discriminator** — no car in this fleet makes 50 kgm (490 Nm), and none
makes only 50 Nm — so the parser decides on the value, not the label.

**3. Zeros pretending to be data.** `max_power` contains `'0'` and `' bhp'`.
`float(s.split()[0])` raises on one and returns a confident zero on the other —
and a zero-power car is worse than a missing one, because the imputer never gets
a chance to fix it.

### Plus the ordinary ones

| Issue | Count | Handling |
|---|---|---|
| Exact duplicate rows | 1,202 (15%) | Dropped — they leak across the train/test split and inflate every score |
| Mixed mileage units (`kmpl` vs `km/kg`) | 88 | Converted to one scale |
| Impossible odometer (0.5–2.4 M km) | 3 | Treated as typos → NaN |
| `Test Drive Car` listings | 5 | Removed — priced like new cars |
| Target skew | 4.19 | Trimmed top 0.5%, then **log-transformed** |

Full documentation in [`data/README.md`](data/README.md).

---

## Why `log(price)`

The target is right-skewed (skew **4.19**), with a tail running to ₹1 crore.

<img src="reports/figures/residuals.png" width="100%">

Squared error is dominated by the largest residuals, so on the raw scale nearly
all of the model's capacity goes into a handful of expensive cars. But the
*business* error is proportional — being ₹200,000 wrong on a ₹300,000 hatchback
is a disaster; the same error on a ₹30,00,000 SUV is a good prediction.

Fitting `log1p(price)` turns "wrong by 200,000 rupees" into "wrong by 40%".
It is implemented with `TransformedTargetRegressor`, so `predict()` still
returns rupees and there is no manual back-transform to forget.

---

## Approach

Everything is a single scikit-learn `Pipeline`, which is what makes the scores
trustworthy:

```
ColumnTransformer
├── numeric      → SimpleImputer(median) → StandardScaler (linear models only)
└── categorical  → SimpleImputer(mode)   → OneHotEncoder(min_frequency=10)
                                            ↓
                                 LightGBM / XGBoost / RF / Ridge
                                            ↓
                          TransformedTargetRegressor(log1p ↔ expm1)
```

**Why the pipeline matters:** imputation and encoding are fitted *inside* each
CV fold. Imputing before splitting is the single most common reason a
beginner's regression score comes out too good — the test set has quietly
contributed to the training median.

### Engineered features

| Feature | Definition | Reasoning |
|---|---|---|
| `car_age` | `2020 − year` | Depreciation follows age, not calendar year |
| `power_per_litre` | `bhp / cc × 1000` | Specific output — separates a strained 1.2 from a relaxed 2.0 |
| `km_per_year` | `km_driven / car_age` | A gently-driven 10-year-old ≠ a 10-year-old taxi |
| `owner_num` | First=1 … Fourth+=4 | A real ordering, so one ordinal column beats four one-hot ones |

---

## Results

5-fold cross-validated RMSE on the training set (test set untouched):

| Model | CV RMSE (₹) | vs baseline |
|---|---:|---:|
| Baseline (median) | 405,262 | — |
| Linear Regression | 139,683 | −66% |
| Ridge Regression | 139,670 | −66% |
| Random Forest | 129,019 | −68% |
| XGBoost | 123,084 | −70% |
| **LightGBM** ✅ | **121,610** | **−70%** |

![Model comparison](reports/figures/model_comparison.png)

### Final model on the held-out test set

| | RMSE (₹) | MAE (₹) | R² | MAPE |
|---|---:|---:|---:|---:|
| Train | 64,536 | 41,752 | 0.973 | 9.8% |
| **Test** | **109,651** | **67,418** | **0.908** | **16.3%** |

The train/test R² gap of 0.065 is mild overfitting — expected for a boosted tree
ensemble, and small enough not to invalidate the model.

---

## The honest part: where it fails

A single R² hides a lot. Broken down by price band:

| Price band (₹) | Listings | MAE (₹) | MAPE |
|---|---:|---:|---:|
| 30k – 217k | 276 | 31,770 | **27.4%** |
| 217k – 340k | 279 | 45,381 | 16.3% |
| 340k – 491k | 272 | 51,644 | 12.8% |
| 491k – 700k | 298 | 70,344 | **11.9%** |
| 700k – 3,000k | 253 | 144,123 | 12.8% |

**The cheapest cars are more than twice as hard to price.** Those cars are old
and high-mileage, and their value depends on condition — dents, service history,
accident record — which is simply not in this dataset. No amount of tuning fixes
a missing variable.

The honest summary is *"reliable in the mid-market, weakest on the cheapest
cars"*, which is far more useful to whoever deploys this than one number. It is
also why the Streamlit app shows a **range**, not a confident point estimate.

---

## What the model learned

![Feature importance](reports/figures/feature_importance.png)

Power and age dominate — matching both the scatter plots and ordinary intuition
about cars, which is a useful check that nothing has leaked or been mis-parsed.

⚠️ Impurity-based importance is **biased toward high-cardinality features**, so
this is a sanity check, not an explanation. The companion churn project uses SHAP, which does not have this problem.

---

## Testing

```bash
pytest tests/ -q   # 12 passed
```

These do **not** assert `R² ≥ 0.90` — that breaks every time the model improves.
They pin down **the transformations that fail silently**:

- the rpm-range regex bug, by name
- `kgm` vs `Nm` decided by magnitude, not label
- `' bhp'` and `'0'` → NaN, not 0
- predictions come back in rupees, not logs (a `TransformedTargetRegressor` leak)
- an unseen brand at serving time degrades gracefully instead of raising
- preprocessing is fitted inside CV folds, not before the split

---

## Project structure

```
├── main.py                       # entry point: train / app / test / data
├── data/
│   ├── raw/cars.csv              # never modified
│   └── README.md                 # every column + every known trap
├── src/
│   ├── config.py                 # paths, feature lists, constants — one source of truth
│   ├── data.py                   # loading, parsing, cleaning, feature engineering
│   ├── features.py               # the ColumnTransformer
│   ├── models.py                 # model zoo + hyperparameter spaces
│   ├── evaluate.py               # metrics + diagnostic plots
│   └── train.py                  # CLI: python -m src.train --tune
├── notebooks/01_eda_and_modelling.ipynb
├── app/streamlit_app.py
├── models/                       # generated: model + metrics.json
├── reports/figures/              # generated: charts
└── tests/test_pipeline.py
```

`config.py` defines what a "feature" is, and the notebook, training script and
app all import it. That is what prevents **train/serve skew** — the bug where the
app computes a feature slightly differently than training did and the model
silently returns garbage.

---

## Environment and reproducibility

The saved model is a **pickle, and a pickle is tied to the scikit-learn version
that wrote it**. Training under 1.5 and loading under 1.7 does not warn and
degrade — it fails outright:

```
AttributeError: Can't get attribute '_RemainderColsList' on
                sklearn.compose._column_transformer
```

`ColumnTransformer` pickled a reference to a private class that no longer exists
in the newer version. Three things guard against this:

1. `requirements.txt` pins scikit-learn to a minor range rather than `>=`.
2. `models/metrics.json` records the `sklearn_version` and `python_version` each
   artifact was trained with.
3. The Streamlit app catches the load failure and tells you to retrain, instead
   of showing a stack trace — and warns if the model loaded but was built with a
   different version, since a near-miss version can load *and behave subtly
   differently*, which is the more dangerous case.

Always train and serve from the same environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py train --tune
python main.py app
```

---

## Limitations

- **Condition is not in the data.** No accident history, service record or
  cosmetic state — that is most of the unexplained error on cheap cars.
- **Asking price, not sold price.** The target is what the seller *listed*.
- **A 2020 snapshot.** Indian used-car prices moved sharply afterwards; this
  would need retraining before real use.
- **Model name is discarded.** Only brand is kept — encoding the ~2,000 model
  names is the biggest improvement left on the table.

## Next steps

1. Target-encode the model name, fitted inside CV folds to avoid leakage.
2. Quantile regression for a genuine prediction *interval*, not a point plus a
   global error band.
3. Drift monitoring — a price model on a 2020 snapshot decays fast.

---

## License

MIT — see [LICENSE](LICENSE).
