# Data

## `raw/cars.csv`

8,128 used-car listings scraped from [CarDekho](https://www.cardekho.com/), an
Indian used-car marketplace. One row is one listing.

| Column | Type | Notes |
|---|---|---|
| `name` | text | Full listing title, e.g. `Maruti Swift Dzire VDI`. Only the first token (the brand) is used. |
| `year` | int | Year of manufacture. |
| `selling_price` | int | **Target.** Asking price in rupees. |
| `km_driven` | int | Odometer reading. Three listings report 0.5–2.4 million km. |
| `fuel` | text | Diesel, Petrol, CNG, LPG. |
| `seller_type` | text | Individual, Dealer, Trustmark Dealer. |
| `transmission` | text | Manual, Automatic. |
| `owner` | text | First / Second / Third / Fourth & Above Owner, Test Drive Car. |
| `mileage` | text | `"23.4 kmpl"` — or `"26.6 km/kg"` for CNG and LPG. |
| `engine` | text | `"1248 CC"`. |
| `max_power` | text | `"74 bhp"` — but also `"0"` and `" bhp"`. |
| `torque` | text | The messy one: `"190Nm@ 2000rpm"`, `"12.7@ 2,700(kgm@ rpm)"`, `"22.4 kgm at 1750-2750rpm"`. |
| `seats` | float | 2–14. |

## Known data quality issues

These are handled in `src/data.py`, and each one is covered by a test:

1. **1,202 exact duplicate rows** — the same listing scraped twice. Left in, they
   leak across the train/test split and inflate every score.
2. **Mixed mileage units** — `km/kg` (CNG/LPG) is not comparable to `kmpl`.
3. **Two torque units in one column**, and the `(kgm@ rpm)` label is unreliable:
   `12.7@ 2,700(kgm@ rpm)` really is kgm, but `145@ 4,100(kgm@ rpm)` is a Maruti
   SX4 producing 145 **Nm**. Magnitude decides the unit, not the label.
4. **rpm ranges** — `1750-2750rpm` needs a midpoint, and the hyphen must not be
   parsed as a minus sign.
5. **Zeros standing in for missing** — `engine`/`max_power` of `0`.
6. **Impossible odometer readings** — above 500,000 km, treated as typos.
7. **Right-skewed target** — skew 4.19 raw, 2.69 after trimming the top 0.5%.
   This is why the model fits `log1p(price)`.

## Processed data

`processed/` is git-ignored. Regenerate it at any time:

```python
from src.data import load_clean
load_clean().to_csv("data/processed/cars_clean.csv", index=False)
```
