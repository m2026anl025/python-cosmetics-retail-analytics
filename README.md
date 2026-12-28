# Cosmetics Retail Analytics in Python

**Which customers will buy again — and what actually drives repeat purchase in an online beauty store?**

A Python data project built on a raw operational extract from an online beauty and skincare retailer: 8,055 customer records, 105 products, 17,558 orders, 28,576 order lines and 3,084 reviews. The work covers the full path from messy raw files to a leak-safe predictive model — data cleaning with an audit trail, business insights, customer feature engineering, and a comparison of three classifiers for predicting repeat purchase.

All data is synthetic (fictional brands and customers), amounts are in INR, and orders span January 2024 onwards.

## Headline results

After cleaning (8,029 real customers, 17,301 attributable orders):

- **₹2.14 crore delivered revenue** across 15,647 delivered orders; average order value **₹1,368** (median ₹1,095).
- **52.5% of buyers are repeat buyers** (3,480 of 6,633 customers who purchased).
- **Skincare is 75.3% of revenue** — one category carries the business; makeup is second at 12.5%.
- **Referral customers are the most valuable**: 60.8% repeat rate and ₹3,191 revenue per customer, against 44.6% and ₹2,242 for marketplace-acquired customers.
- **Deep first-order discounts do not buy loyalty**: customers with a 21–40% discount on their first order repeat at 53.8%, essentially the same as full-price first orders (53.5%) — while their first basket is worth ₹1,060 against ₹1,631.
- **Returns run at 5.7% of orders**, spread evenly across categories; top reasons are wrong shade, transit damage and changed mind.
- **Repeat-purchase model**: predicting a delivered purchase in the six months after a 31 March 2026 cutoff, a random forest reaches **ROC-AUC 0.886**, ahead of a decision tree (0.871) and logistic regression (0.864). Recency — days since the last order — is by far the strongest signal.

![Monthly delivered orders and revenue](images/monthly_orders_revenue.png)

## The data was not clean

The extract arrives the way real operational data does. Every issue found, and the fix applied, is recorded in [`results/data_quality_audit.csv`](results/data_quality_audit.csv). Highlights:

- Order status written **10 different ways** (`Delivered`, `DELIVERED`, `Canceled`, …); gender in 13 spellings; cities under old names (Bombay, Bangalore); the skincare category split as `Skincare` vs `Skin Care`.
- **104 duplicate orders**, 30 duplicate reviews, orders pointing at customers who do not exist.
- **25 internal test accounts** whose orders explain the extreme totals (up to ₹89,232) — removed with their orders.
- Impossible values: ages of −1, 0, 150 and 999; order-line quantities of −1, 0 and up to 99; 0-star ratings.
- Prices stored as text with the rupee symbol (`₹399`), and dates in three different formats.

Missing values that carry no safe fix (gender, age, skin type) are left missing in the cleaned tables and handled explicitly inside the modelling pipeline.

## Insights

![Revenue by category](images/category_revenue.png)

![Repeat rate by acquisition channel](images/repeat_rate_by_acquisition_channel.png)

Acquisition quality decides lifetime value: referral, offline-store and organic-search customers repeat far more often than influencer, paid-search and marketplace customers. Growing the referral programme is worth more than buying more paid traffic of the same quality.

![First-order discount vs repeat purchase](images/discount_vs_repeat.png)

Discounting the first order mostly subsidises customers who would have returned anyway. The money is better spent on the second-order experience.

![Returns by category](images/returns_by_category.png)

Return intensity barely differs by category, so the fix is operational — shade guidance, accurate product descriptions and transit packaging — not delisting a category.

## Predicting repeat purchase, without leakage

Features describe each customer using only activity **on or before 31 March 2026**: RFM-style behaviour (recency, frequency, spend, average order value), discount and coupon habits, return and cancellation rates, basket breadth across categories and brands, review behaviour, tenure and profile fields. The target — at least one delivered order between 1 April and 30 September 2026 — sits strictly after the cutoff, so the model never sees the future it predicts. 6,863 customers were eligible; 18.2% bought again in the target window.

| Model | ROC-AUC | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.864 | 0.770 | 0.432 | 0.837 |
| Decision Tree | 0.871 | 0.791 | 0.459 | 0.849 |
| **Random Forest** | **0.886** | **0.825** | **0.513** | **0.769** |

Stratified 75/25 split (5,147 train / 1,716 test), class-weighted, median imputation and one-hot encoding inside each pipeline.

![ROC curves](images/roc_curves.png)

![Feature importance](images/feature_importance.png)

Recency dominates, followed by tenure and spend per month. Profile attributes (age, city, skin type, acquisition channel) add little once behaviour is known — a useful, slightly humbling result for anyone planning to target retention campaigns on demographics alone.

**Limits:** the data is synthetic, so absolute performance will not transfer to a real store; a single cutoff means the model should be re-validated on later cutoffs before operational use; and the 0.5 decision threshold should be tuned to the cost of contacting a non-buyer versus missing a buyer.

## Repository structure

```
├── notebooks/
│   ├── 01_data_cleaning.ipynb                    # profiling, cleaning decisions, audit trail
│   ├── 02_insights_eda.ipynb                     # five business questions, answered with data
│   └── 03_feature_engineering_and_modelling.ipynb# leak-safe features + model comparison
├── src/
│   ├── cleaning.py        # reusable cleaning routines with audit logging
│   ├── features.py        # cutoff-based customer feature builder
│   ├── modelling.py       # logistic regression / decision tree / random forest
│   └── run_pipeline.py    # end-to-end: clean -> insights -> features -> models -> charts
├── data/                  # raw extract (see note on web events below)
├── results/               # audit table, KPIs, summaries, model comparison, feature table
└── images/                # charts used in this README
```

## How to run

```bash
pip install -r requirements.txt
python src/run_pipeline.py     # regenerates results/ and images/
jupyter notebook notebooks/    # or open the notebooks directly — outputs are saved
```

The full web-events log (about 315,000 browsing events, 25 MB) is not included in the repository to keep it light; a 5,000-row sample is in `data/web_events_sample.csv`, and the code runs with or without the full file. Column definitions are in [`data/data_dictionary.md`](data/data_dictionary.md).

## Skills demonstrated

Python · pandas data cleaning and validation · exploratory data analysis · feature engineering with leakage control · scikit-learn pipelines (imputation, encoding, class weighting) · logistic regression, decision trees and random forests · model evaluation with ROC-AUC, precision and recall · matplotlib / seaborn visualisation · reproducible project structure
