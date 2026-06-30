# Personal Finance Tracker — Income, Expense & Savings Analysis

Analysis of 5 years (2020–2024) of synthetic personal finance transactions, covering
monthly spending trends, category breakdowns, savings rate, and outlier detection.

---

## What the data shows

**Total expenses exceed total income — but a data quality issue distorts the real picture.**
As labeled in the dataset, total income is £734,087 and total expense is £1,227,194,
implying a net deficit of −£493,107 over 5 years. However, the `Salary` category
(£149,053.55) is mislabeled as `Type = Expense` rather than `Income` in this dataset.
Correcting for this mentally: true income ≈ £883,141, true expense ≈ £1,078,141,
true net deficit ≈ −£195,000 — still negative, but less than half the headline figure.
**This is flagged as a known data quality issue, not corrected in the underlying data.**

**Travel is the top labeled expense category** at £169,498, followed closely by Rent
(£162,075) and Food & Drink (£159,493). Salary appears 4th (£149,054) due to the
mislabeling noted above.

**All statistical outliers are Income transactions, not Expenses.**
Using IQR-based outlier detection (values beyond Q3 + 1.5×IQR, threshold ≈ £3,338),
88 outlier transactions were found — all 88 are Income (Investment/Other categories).
Zero Expense transactions qualify as outliers, suggesting no unusual or erratic
spending behavior in this dataset — only occasional large income events.

**Monthly expense is highly unpredictable — regression does not help here.**
Unlike the Carbon Footprint project (R² = 0.9948), a degree-3 polynomial regression
fitted on monthly expense totals achieved R² = 0.008 — barely better than predicting
the flat historical average every month (which by definition scores R² = 0.0). This
indicates personal monthly spending in this dataset is dominated by random
month-to-month variation rather than a learnable systematic trend.

---

## Analysis performed

| Analysis | Method used |
|----------|-------------|
| Date conversion | `pd.to_datetime()` |
| Datetime feature extraction | `.dt.year`, `.dt.month`, `.dt.day_name()`, `.dt.quarter` |
| Set datetime index | `set_index('Date')` |
| Monthly expense aggregation | `resample('ME').sum()` — calendar-based, not row-based |
| Running total over time | `np.cumsum()` |
| Outlier detection | IQR method: `quantile(0.25)`, `quantile(0.75)`, Q3 + 1.5×IQR |
| Category-level spend breakdown | `groupby('Category')['Amount'].sum()` |
| Income vs Expense totals | Boolean filtering + `.sum()` |
| Trend modeling attempt | `PolynomialFeatures(degree=3)` + `LinearRegression` |
| Baseline comparison | Flat average prediction vs polynomial model (R² comparison) |

---

## Key findings

```
Total transactions:          1,500
Date range:                  Jan 2020 – Dec 2024 (5 years)
Total income (as labeled):   £734,087.00
Total expense (as labeled):  £1,227,194.37
Net savings (as labeled):    −£493,107.37
Net savings (corrected for
  Salary mislabeling):       ≈ −£195,000

Top expense category:        Travel — £169,497.79
Outliers detected:           88 (all Income, 0 Expense)
Outlier threshold:           > £3,338.32

Polynomial regression R²:    0.008
Baseline (avg) R²:           0.000
Conclusion:                  Regression provides negligible improvement —
                              monthly expense is largely unpredictable noise
```

---

## Known data quality issue

The `Salary` category is labeled `Type = Expense` in the source dataset, which is
logically inconsistent (salary is income). This was deliberately **not corrected** in
the underlying data — only flagged here — to preserve data integrity and avoid making
unverified assumptions about the source. All totals above are reported both as-labeled
and with this anomaly noted.

---

## Stack

```
Python 3.x
├── pandas        — to_datetime, dt accessors, set_index, resample, groupby
├── numpy         — cumsum, ones, quantile-based IQR calculation
├── matplotlib    — line charts, scatter + fit overlay
└── scikit-learn  — PolynomialFeatures, LinearRegression, r2_score
```

---

## Data source

Kaggle — "Personal Finance Data" (synthetic)
**URL:** https://www.kaggle.com/datasets/ramyapintchy/personal-finance-data

---

## Run it yourself

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook
```

Download the CSV from the link above, place it in your project folder, then open
`personal_finance_analysis.ipynb` and run cells in order.

---

## Limitations

This is a synthetic dataset (transaction descriptions are placeholder text, not real
purchases), so findings reflect the generative pattern of the dataset rather than real
financial behavior. The Salary/Expense mislabeling is a known limitation of the source
data. With only 60 monthly data points, statistical power for trend detection is limited.

---

*Built as Project C of a self-directed AI Engineering learning path — focusing on
datetime handling, resample() vs rolling(), IQR outlier detection, and recognizing
when regression is NOT the right tool (baseline comparison).*
