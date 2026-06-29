# Airline Flight Price Analysis — EDA & Predictive Model Report

**Dataset:** 300,153 flight listings | **Routes:** 6 Indian cities | **Airlines:** 6

---

## 1. Data Overview

- 300,153 rows, no missing values in any column.
- 531 duplicate rows detected (not removed — they represent genuinely repeated listings across scrape dates, not data errors, but worth flagging for any downstream deduplication needs).
- Covers 6 airlines, 6 source/destination cities, 2 cabin classes (Economy/Business), 3 stop categories, and a 1–49 day booking window.

---

## 2. Pricing Patterns

![Price Distribution](01_price_distribution.png)

Price is **strongly bimodal** — one cluster around Rs. 4,000–8,000 (Economy) and a second, much higher cluster above Rs. 40,000 (Business). The median price (Rs. 7,425) is far below the mean (Rs. 20,890), confirming the distribution is heavily right-skewed by Business-class fares.

### Class is the dominant price factor

![Price by Class and Stops](03_price_by_class_stops.png)

- **Business class averages Rs. 52,540** vs. **Economy at Rs. 6,572** — roughly **8x** more expensive.
- Non-stop (zero-stop) flights are actually the *cheapest* on average (Rs. 9,376), while one-stop flights average the highest (Rs. 22,901) — likely because one-stop itineraries skew toward longer-haul/connecting Business-class routes rather than reflecting a "stops add cost" effect directly.

### Airline pricing tiers

![Price by Airline](02_price_by_airline.png)

Airlines split into two clear pricing tiers:
- **Premium tier:** Vistara (avg Rs. 30,397) and Air India (avg Rs. 23,507) — both offer Business class and dominate that segment.
- **Budget tier:** AirAsia (Rs. 4,091), Indigo (Rs. 5,324), GO First (Rs. 5,652), SpiceJet (Rs. 6,179) — all primarily Economy carriers.

Vistara also carries the most volume (127,859 of 300,153 flights, 43%), so its premium pricing has outsized influence on the overall average.

### Booking lead time matters — but mainly at the very end

![Price vs Days Left](04_price_vs_days_left.png)

Average price stays flat (~Rs. 19,000–20,000) from 49 days out down to about 10 days before departure, then **spikes sharply** in the final 1–2 weeks, peaking around Rs. 30,200 at 2 days left. **Booking more than ~10 days in advance captures nearly all the available savings** — there's little benefit to booking earlier than that, but a real penalty for booking very last-minute.

### Duration vs. price

![Duration vs Price](05_duration_vs_price.png)

Within each class, price and duration show only a loose relationship — class is doing far more work than flight length in determining price, visible in the two horizontal price "bands" by class.

### Most expensive routes

![Top Routes by Price](06_top_routes_by_price.png)

The highest average-price routes are concentrated on a handful of city pairs — useful for identifying premium-route demand if cross-referenced with booking volume.

---

## 3. Predictive Model: Price Estimation

Three models were trained with `GridSearchCV` (3-fold CV) to predict price from flight attributes (airline, route, timing, class, stops, duration, days left):

![Model Comparison](07_model_comparison.png)

| Model | CV R² | Test R² | MAE | RMSE | MAPE |
|---|---|---|---|---|---|
| **HistGradientBoosting** | 0.975 | **0.975** | **Rs. 2,115** | **Rs. 3,595** | **16.2%** |
| Random Forest | 0.970 | 0.970 | Rs. 2,138 | Rs. 3,967 | 14.5% |
| Linear Regression (Ridge) | 0.905 | 0.905 | Rs. 4,625 | Rs. 7,014 | 43.5% |

**Best model: HistGradientBoosting** — explains 97.5% of price variance, with a typical error of ~Rs. 2,100 (~16% off on average, though Random Forest edges it out slightly on MAPE at 14.5%). This is a strong, production-usable result, a sharp contrast to the churn project where the same approach only reached ~63% predictive power — here the price-determining factors are almost entirely captured by the available columns. HistGradientBoosting was chosen as the deployed model because it matches Random Forest's accuracy at roughly **1/400th the file size** (under 1MB vs. several hundred MB for a deep Random Forest) and trains ~5x faster, making it far more practical to deploy.

![Actual vs Predicted](08_actual_vs_predicted.png)

The actual-vs-predicted plot sits tightly along the diagonal across the full price range, with only mild scatter at the highest Business-class fares (where pricing has more outlier variability — likely premium seating tiers or surge pricing not captured by the available fields).

### What drives the prediction

![Feature Importance](09_feature_importance.png)

**Cabin class alone accounts for ~91% of the model's predictive power** — by far the dominant factor. Duration (4.7%) and days-left (1.2%) contribute modestly; airline, route, and timing details add only marginal additional signal once class is known.

---

## 4. Business Recommendations

1. **Lead with class in any pricing or recommendation tool.** Since class explains the vast majority of price variation, any simplified pricing estimator, filter, or customer-facing tool should treat Economy/Business as the primary lever, with other factors as secondary refinements.

2. **Advise travelers to book by ~10 days out, not earlier.** Prices are flat from 49 to ~10 days before departure, so encouraging earlier booking has little savings benefit beyond ensuring availability. The real win is *avoiding the last-week price spike* (prices nearly double in the final 10 days).

3. **Use the HistGradientBoosting model for fare-estimation features** (e.g., "expected price" in a search tool, dynamic pricing checks, fraud/anomaly detection on quoted fares) — it's accurate to within ~16% on average, deploys as a sub-1MB file, and is ready to use as-is.

4. **Investigate the premium-tier / budget-tier split commercially.** Vistara and Air India operate in a fundamentally different pricing tier than the four budget carriers. Any competitive pricing analysis or market-share strategy should treat these as two distinct markets rather than one undifferentiated airline pool.

5. **For Business-class pricing specifically**, consider adding features the current dataset lacks (seat availability, demand/load factor, advance promotional fares) — this is where the model's prediction error concentrates, suggesting unmodeled pricing dynamics at the high end.

---

## 5. Artifacts Produced

| File | Description |
|---|---|
| `01_price_distribution.png` – `09_feature_importance.png` | All visualizations referenced above |
| `model_comparison.csv` | Full metrics table for all 3 models |
| `best_model.pkl` | Trained HistGradientBoosting price model (production-ready, <1MB) |
| `scaler.pkl` | StandardScaler (required for Ridge inference path) |
| `label_encoders.pkl` | LabelEncoders for all categorical features |
| `feature_columns.json` | Exact feature order expected by the model |
| `summary.json` | Machine-readable summary of all stats in this report |
