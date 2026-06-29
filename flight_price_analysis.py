# -*- coding: utf-8 -*-
"""
Airline Flight Price Prediction — Full Pipeline
  - EDA on routes, airlines, pricing patterns
  - Feature engineering
  - Model training (Linear Regression, Random Forest, HistGradientBoosting) with GridSearchCV
  - Visualizations + model persistence + business report
"""

import os
import json
import time
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

OUT_DIR = 'flight_outputs'
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110
ACCENT = '#2E86AB'
ACCENT2 = '#E63946'
ACCENT3 = '#6BAA75'

# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================
print("="*70); print("STEP 1: LOADING DATA"); print("="*70)

df = pd.read_csv('airlines_flights_data__3_.csv')
df = df.drop(columns=[c for c in df.columns if 'Unnamed' in c], errors='ignore')
df = df.drop(columns=['index'], errors='ignore')
print(f"Shape   : {df.shape}")
print(f"Columns : {df.columns.tolist()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# =============================================================================
# STEP 2 — EXPLORATORY DATA ANALYSIS
# =============================================================================
print("\n" + "="*70); print("STEP 2: EXPLORATORY DATA ANALYSIS"); print("="*70)

print(f"\nPrice stats:\n{df['price'].describe()}")
print(f"\nAvg price by airline:\n{df.groupby('airline')['price'].mean().sort_values(ascending=False).round(0)}")
print(f"\nAvg price by class:\n{df.groupby('class')['price'].mean().round(0)}")
print(f"\nAvg price by stops:\n{df.groupby('stops')['price'].mean().round(0)}")
print(f"\nFlights by airline:\n{df['airline'].value_counts()}")
print(f"\nFlights by class:\n{df['class'].value_counts()}")

eda_stats = {
    'avg_price_by_airline': df.groupby('airline')['price'].mean().round(0).to_dict(),
    'avg_price_by_class': df.groupby('class')['price'].mean().round(0).to_dict(),
    'avg_price_by_stops': df.groupby('stops')['price'].mean().round(0).to_dict(),
    'flights_by_class': df['class'].value_counts().to_dict(),
}

# =============================================================================
# STEP 3 — FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*70); print("STEP 3: FEATURE ENGINEERING"); print("="*70)

df_feat = df.copy()
df_feat['route'] = df_feat['source_city'] + ' -> ' + df_feat['destination_city']

cat_cols = ['airline', 'source_city', 'departure_time', 'stops', 'arrival_time', 'destination_city', 'class']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_feat[col + '_enc'] = le.fit_transform(df_feat[col].astype(str))
    encoders[col] = le
    print(f"  Encoded {col} -> {col}_enc")

feature_cols = [c + '_enc' for c in cat_cols] + ['duration', 'days_left']
X = df_feat[feature_cols].copy()
y = df_feat['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n  Train: {X_train.shape}   Test: {X_test.shape}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# =============================================================================
# STEP 4 — MODEL TRAINING WITH GRIDSEARCHCV
# =============================================================================
print("\n" + "="*70); print("STEP 4: MODEL TRAINING WITH GRIDSEARCHCV"); print("="*70)

cv = KFold(n_splits=3, shuffle=True, random_state=42)

configs = {
    'Linear Regression': {
        'estimator': Ridge(random_state=42),
        'use_scaled': True,
        'params': {'alpha': [0.1, 1.0, 10.0]}
    },
    'Random Forest': {
        'estimator': RandomForestRegressor(random_state=42, n_jobs=-1),
        'use_scaled': False,
        'params': {'n_estimators': [100], 'max_depth': [10, 12]}
    },
    'HistGradientBoosting': {
        'estimator': HistGradientBoostingRegressor(random_state=42),
        'use_scaled': False,
        'params': {'max_iter': [150, 250], 'max_depth': [None, 12]}
    }
}

results = {}
for name, cfg in configs.items():
    t0 = time.time()
    Xtr = X_train_sc if cfg['use_scaled'] else X_train.values
    Xte = X_test_sc if cfg['use_scaled'] else X_test.values

    grid = GridSearchCV(cfg['estimator'], cfg['params'], scoring='r2', cv=cv, n_jobs=-1)
    grid.fit(Xtr, y_train)
    best_model = grid.best_estimator_
    y_pred = best_model.predict(Xte)

    results[name] = dict(
        model=best_model,
        y_pred=y_pred,
        cv_r2=grid.best_score_,
        test_r2=r2_score(y_test, y_pred),
        mae=mean_absolute_error(y_test, y_pred),
        rmse=np.sqrt(mean_squared_error(y_test, y_pred)),
        mape=mean_absolute_percentage_error(y_test, y_pred) * 100,
        best_params=grid.best_params_,
        use_scaled=cfg['use_scaled'],
        train_time=time.time() - t0
    )
    r = results[name]
    print(f"\n  {name}  (fit time: {r['train_time']:.1f}s)")
    print(f"    Best params : {grid.best_params_}")
    print(f"    CV R2       : {r['cv_r2']:.4f}")
    print(f"    Test R2     : {r['test_r2']:.4f}")
    print(f"    MAE         : Rs.{r['mae']:.0f}")
    print(f"    RMSE        : Rs.{r['rmse']:.0f}")
    print(f"    MAPE        : {r['mape']:.2f}%")

# =============================================================================
# STEP 5 — MODEL COMPARISON
# =============================================================================
print("\n" + "="*70); print("STEP 5: MODEL COMPARISON"); print("="*70)

comparison_rows = []
for name, r in results.items():
    comparison_rows.append({
        'Model': name, 'CV R2': round(r['cv_r2'], 4), 'Test R2': round(r['test_r2'], 4),
        'MAE': round(r['mae'], 0), 'RMSE': round(r['rmse'], 0), 'MAPE %': round(r['mape'], 2)
    })
comparison_df = pd.DataFrame(comparison_rows).sort_values('Test R2', ascending=False).reset_index(drop=True)
print("\n" + comparison_df.to_string(index=False))
comparison_df.to_csv(os.path.join(OUT_DIR, 'model_comparison.csv'), index=False)

best_name = comparison_df.iloc[0]['Model']
best = results[best_name]
print(f"\n>>> Best model: {best_name} (Test R2 = {best['test_r2']:.4f}, MAE = Rs.{best['mae']:.0f})")

# =============================================================================
# STEP 6 — FEATURE IMPORTANCE
# =============================================================================
print("\n" + "="*70); print("STEP 6: FEATURE IMPORTANCE"); print("="*70)

feature_importance = {}
for name in ['Random Forest', 'HistGradientBoosting']:
    model = results[name]['model']
    if hasattr(model, 'feature_importances_'):
        fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        feature_importance[name] = fi
        print(f"\n{name}:")
        for feat, val in fi.items():
            print(f"  {feat:<22} {val:.4f}")

# =============================================================================
# STEP 7 — VISUALIZATIONS
# =============================================================================
print("\n" + "="*70); print("STEP 7: GENERATING VISUALIZATIONS"); print("="*70)

# 7.1 Price distribution
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(df['price'], bins=60, color=ACCENT, ax=ax, kde=True)
ax.set_title('Flight Price Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Price (Rs.)')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '01_price_distribution.png'))
plt.close()
print("  Saved: 01_price_distribution.png")

# 7.2 Price by airline (boxplot)
fig, ax = plt.subplots(figsize=(10, 5.5))
order = df.groupby('airline')['price'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='airline', y='price', order=order, ax=ax, palette='Blues_r')
ax.set_title('Price Distribution by Airline', fontsize=14, fontweight='bold')
ax.set_xlabel(''); ax.set_ylabel('Price (Rs.)')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '02_price_by_airline.png'))
plt.close()
print("  Saved: 02_price_by_airline.png")

# 7.3 Price by class & stops
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x='class', y='price', ax=axes[0], palette=[ACCENT, ACCENT2])
axes[0].set_title('Price by Class', fontweight='bold')
stop_order = ['zero', 'one', 'two_or_more']
sns.boxplot(data=df, x='stops', y='price', order=stop_order, ax=axes[1], palette='Greens')
axes[1].set_title('Price by Number of Stops', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '03_price_by_class_stops.png'))
plt.close()
print("  Saved: 03_price_by_class_stops.png")

# 7.4 Price vs days_left (booking lead time)
fig, ax = plt.subplots(figsize=(9, 5.5))
trend = df.groupby('days_left')['price'].mean()
ax.plot(trend.index, trend.values, color=ACCENT2, linewidth=2)
ax.fill_between(trend.index, trend.values, alpha=0.15, color=ACCENT2)
ax.set_title('Average Price vs. Days Left Before Departure', fontsize=14, fontweight='bold')
ax.set_xlabel('Days Left'); ax.set_ylabel('Average Price (Rs.)')
ax.invert_xaxis()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '04_price_vs_days_left.png'))
plt.close()
print("  Saved: 04_price_vs_days_left.png")

# 7.5 Duration vs price
fig, ax = plt.subplots(figsize=(8, 5.5))
sample = df.sample(min(8000, len(df)), random_state=42)
sns.scatterplot(data=sample, x='duration', y='price', hue='class', alpha=0.35, ax=ax,
                 palette=[ACCENT, ACCENT2], s=15)
ax.set_title('Flight Duration vs. Price', fontsize=14, fontweight='bold')
ax.set_xlabel('Duration (hours)'); ax.set_ylabel('Price (Rs.)')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '05_duration_vs_price.png'))
plt.close()
print("  Saved: 05_duration_vs_price.png")

# 7.6 Top routes by avg price
fig, ax = plt.subplots(figsize=(9, 6))
route_price = df_feat.groupby('route')['price'].mean().sort_values(ascending=False).head(10)
ax.barh(route_price.index[::-1], route_price.values[::-1], color=ACCENT3)
ax.set_title('Top 10 Routes by Average Price', fontsize=14, fontweight='bold')
ax.set_xlabel('Average Price (Rs.)')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '06_top_routes_by_price.png'))
plt.close()
print("  Saved: 06_top_routes_by_price.png")

# 7.7 Model comparison
fig, ax = plt.subplots(figsize=(8, 5.5))
x = np.arange(len(comparison_df))
ax.bar(x, comparison_df['Test R2'], color=[ACCENT, ACCENT3, ACCENT2][:len(comparison_df)])
for i, v in enumerate(comparison_df['Test R2']):
    ax.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(comparison_df['Model'])
ax.set_ylim(0, 1.05)
ax.set_title('Model Comparison — Test R²', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '07_model_comparison.png'))
plt.close()
print("  Saved: 07_model_comparison.png")

# 7.8 Actual vs Predicted (best model)
fig, ax = plt.subplots(figsize=(7, 7))
sample_idx = np.random.RandomState(42).choice(len(y_test), min(5000, len(y_test)), replace=False)
ax.scatter(y_test.values[sample_idx], best['y_pred'][sample_idx], alpha=0.25, s=12, color=ACCENT)
lims = [0, max(y_test.max(), best['y_pred'].max())]
ax.plot(lims, lims, 'r--', linewidth=1.5, label='Perfect prediction')
ax.set_xlabel('Actual Price (Rs.)'); ax.set_ylabel('Predicted Price (Rs.)')
ax.set_title(f'Actual vs. Predicted Price — {best_name}', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '08_actual_vs_predicted.png'))
plt.close()
print("  Saved: 08_actual_vs_predicted.png")

# 7.9 Feature importance (best tree model)
fi_model_name = 'HistGradientBoosting' if best_name == 'HistGradientBoosting' else 'Random Forest'
if fi_model_name not in feature_importance:
    fi_model_name = list(feature_importance.keys())[0]
fi = feature_importance[fi_model_name].sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
ax.barh(fi.index, fi.values, color=ACCENT)
ax.set_title(f'Feature Importance — {fi_model_name}', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '09_feature_importance.png'))
plt.close()
print("  Saved: 09_feature_importance.png")

# =============================================================================
# STEP 8 — MODEL PERSISTENCE
# =============================================================================
print("\n" + "="*70); print("STEP 8: SAVING MODEL ARTIFACTS"); print("="*70)

joblib.dump(best['model'], os.path.join(OUT_DIR, 'best_model.pkl'))
joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler.pkl'))
joblib.dump(encoders, os.path.join(OUT_DIR, 'label_encoders.pkl'))
with open(os.path.join(OUT_DIR, 'feature_columns.json'), 'w') as f:
    json.dump(feature_cols, f, indent=2)
print(f"  Saved: best_model.pkl ({best_name})")
print("  Saved: scaler.pkl, label_encoders.pkl, feature_columns.json")

# =============================================================================
# STEP 9 — SUMMARY JSON
# =============================================================================
summary = {
    'n_flights': len(df),
    'price_stats': df['price'].describe().round(2).to_dict(),
    'eda': eda_stats,
    'best_model': best_name,
    'best_model_params': best['best_params'],
    'model_comparison': comparison_df.to_dict('records'),
    'top_features': feature_importance[fi_model_name].head(5).round(4).to_dict(),
}
with open(os.path.join(OUT_DIR, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, default=str)

print("\n" + "="*70); print("PIPELINE COMPLETE"); print("="*70)
print(f"All outputs saved to: {OUT_DIR}/")
