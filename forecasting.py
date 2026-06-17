"""
Retail Sales Forecasting — Time Series Analysis
Author: Amit Choudhury
Tools: Python (pandas, NumPy, statsmodels), matplotlib, SQL-style aggregation
Description: Analyzes 4 years of daily retail sales, decomposes trend/seasonality,
             and forecasts next 90 days using Holt-Winters Exponential Smoothing.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

BLUE, ACCENT, GREEN, RED, ORANGE, GRAY = '#1B3A6B','#2563EB','#16A34A','#DC2626','#EA580C','#64748B'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.3, 'figure.facecolor': '#F8FAFC', 'axes.facecolor': '#F8FAFC',
})

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD & AGGREGATE
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: DATA LOADING & MONTHLY AGGREGATION")
print("=" * 60)

df = pd.read_csv('retail_sales_daily.csv', parse_dates=['date'])
ts = df.groupby('date')['daily_sales'].sum()
ts.index = pd.DatetimeIndex(ts.index)
ts = ts.asfreq('D').interpolate()

monthly = ts.resample('MS').sum()
print(f"Daily records: {len(ts)} | Monthly records: {len(monthly)}")
print(f"Date range: {ts.index.min().date()} to {ts.index.max().date()}")
print()

# Regional breakdown
region_summary = df.groupby('region')['daily_sales'].agg(['sum', 'mean']).round(0)
region_summary.columns = ['total_sales', 'avg_daily_sales']
print("Regional Summary:")
print(region_summary.sort_values('total_sales', ascending=False))
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — SEASONAL DECOMPOSITION
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 2: SEASONAL DECOMPOSITION")
print("=" * 60)

decomposition = seasonal_decompose(ts, model='additive', period=365)
print("Decomposed into: Trend, Seasonal, Residual components")
print(f"Trend range: {decomposition.trend.min():.0f} to {decomposition.trend.max():.0f}")
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — TRAIN/TEST SPLIT & FORECASTING MODEL
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 3: HOLT-WINTERS FORECASTING MODEL")
print("=" * 60)

train = ts[:-90]
test = ts[-90:]

model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=365,
                               damped_trend=True)
fit = model.fit()

test_pred = fit.forecast(90)
mae = mean_absolute_error(test, test_pred)
mape = mean_absolute_percentage_error(test, test_pred) * 100

print(f"Train size: {len(train)} days | Test size: {len(test)} days")
print(f"MAE  (test set): {mae:.1f} units")
print(f"MAPE (test set): {mape:.1f}%")
print()

# Final model on full data, forecast next 90 days
final_model = ExponentialSmoothing(ts, trend='add', seasonal='add', seasonal_periods=365,
                                     damped_trend=True).fit()
future_dates = pd.date_range(ts.index[-1] + pd.Timedelta(days=1), periods=90, freq='D')
future_forecast = final_model.forecast(90)

print(f"Next 90-day forecast: avg {future_forecast.mean():.0f} units/day")
print(f"Forecasted total next quarter: {future_forecast.sum():,.0f} units")
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — SQL-STYLE MONTHLY KPI TABLE
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 4: MONTHLY KPI SUMMARY")
print("=" * 60)

monthly_df = monthly.reset_index()
monthly_df.columns = ['month', 'total_sales']
monthly_df['mom_growth_pct'] = (monthly_df['total_sales'].pct_change() * 100).round(1)
monthly_df['yoy_growth_pct'] = (monthly_df['total_sales'].pct_change(12) * 100).round(1)
print(monthly_df.tail(12).to_string(index=False))
monthly_df.to_csv('monthly_sales_kpi.csv', index=False)
print("\n✓ Monthly KPI table saved: monthly_sales_kpi.csv")
print()

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 5: GENERATING DASHBOARD")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(20, 11))
fig.suptitle('Retail Sales Forecasting Dashboard — Time Series Analysis',
             fontsize=16, fontweight='bold', color=BLUE, y=0.99)

# 1. Full historical trend
axes[0,0].plot(ts.index, ts.values, color=ACCENT, linewidth=0.8, alpha=0.6)
axes[0,0].plot(decomposition.trend.index, decomposition.trend.values, color=BLUE, linewidth=2.5, label='Trend')
axes[0,0].set_title('Historical Daily Sales (2022–2025)', fontweight='bold', color=BLUE)
axes[0,0].set_ylabel('Units Sold', color=GRAY)
axes[0,0].legend(fontsize=9)

# 2. Monthly sales bar
axes[0,1].bar(range(len(monthly)), monthly.values, color=ACCENT, width=0.8)
tick_idx = range(0, len(monthly), 6)
axes[0,1].set_xticks(list(tick_idx))
axes[0,1].set_xticklabels([monthly.index[i].strftime('%b %y') for i in tick_idx], rotation=45, ha='right', fontsize=8)
axes[0,1].set_ylabel('Monthly Total Sales', color=GRAY)
axes[0,1].set_title('Monthly Sales Volume', fontweight='bold', color=BLUE)

# 3. Regional comparison
reg_sorted = region_summary.sort_values('total_sales', ascending=True)
axes[0,2].barh(reg_sorted.index, reg_sorted['total_sales']/1e6, color=[BLUE,ACCENT,GREEN,ORANGE])
axes[0,2].set_xlabel('Total Sales (Millions)', color=GRAY)
axes[0,2].set_title('Total Sales by Region', fontweight='bold', color=BLUE)
for i, v in enumerate(reg_sorted['total_sales']/1e6):
    axes[0,2].text(v+0.02, i, f'{v:.1f}M', va='center', fontsize=9, color=GRAY)

# 4. Seasonal pattern (yearly)
seasonal_yr = decomposition.seasonal['2024-01-01':'2024-12-31']
axes[1,0].plot(seasonal_yr.index, seasonal_yr.values, color=GREEN, linewidth=2)
axes[1,0].fill_between(seasonal_yr.index, seasonal_yr.values, 0, alpha=0.15, color=GREEN)
axes[1,0].set_title('Yearly Seasonal Pattern\n(Diwali spike visible in Oct/Nov)', fontweight='bold', color=BLUE)
axes[1,0].set_ylabel('Seasonal Effect', color=GRAY)
axes[1,0].tick_params(axis='x', rotation=45)

# 5. Test set: actual vs predicted
axes[1,1].plot(test.index, test.values, color=BLUE, linewidth=2, label='Actual')
axes[1,1].plot(test_pred.index, test_pred.values, color=RED, linewidth=2, linestyle='--', label='Predicted')
axes[1,1].set_title(f'Model Validation (Last 90 Days)\nMAPE: {mape:.1f}%', fontweight='bold', color=BLUE)
axes[1,1].set_ylabel('Daily Sales', color=GRAY)
axes[1,1].legend(fontsize=9)
axes[1,1].tick_params(axis='x', rotation=45)

# 6. Future forecast
recent = ts[-120:]
axes[1,2].plot(recent.index, recent.values, color=BLUE, linewidth=1.8, label='Historical')
axes[1,2].plot(future_forecast.index, future_forecast.values, color=GREEN, linewidth=2.2,
               linestyle='--', label='90-Day Forecast')
axes[1,2].axvline(ts.index[-1], color=GRAY, linestyle=':', linewidth=1.5)
axes[1,2].set_title('Next 90-Day Sales Forecast', fontweight='bold', color=BLUE)
axes[1,2].set_ylabel('Daily Sales', color=GRAY)
axes[1,2].legend(fontsize=9)
axes[1,2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('sales_forecast_dashboard.png', dpi=150, bbox_inches='tight', facecolor='#F8FAFC')
plt.close()
print("✓ Dashboard saved: sales_forecast_dashboard.png")
print()
print("=" * 60)
print(f"KEY INSIGHT: Model achieves {mape:.1f}% MAPE on validation.")
print(f"Next quarter forecast: {future_forecast.sum():,.0f} total units")
print("=" * 60)
