import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(33)

dates = pd.date_range('2022-01-01', '2025-12-31', freq='D')
n = len(dates)

t = np.arange(n)
trend = 500 + t * 0.45                                    # upward trend
yearly_season = 150 * np.sin(2 * np.pi * t / 365.25)       # yearly seasonality
weekly_season = 80 * np.sin(2 * np.pi * t / 7)             # weekly seasonality
noise = np.random.normal(0, 60, n)

# Festive/holiday spikes (Diwali-like burst in Oct/Nov each year)
holiday_boost = np.zeros(n)
for year in range(2022, 2026):
    diwali_approx = pd.Timestamp(f'{year}-11-01')
    mask = (dates >= diwali_approx - pd.Timedelta(days=10)) & (dates <= diwali_approx + pd.Timedelta(days=5))
    holiday_boost[mask] = 350

sales = trend + yearly_season + weekly_season + noise + holiday_boost
sales = np.clip(sales, 100, None)

df = pd.DataFrame({
    'date': dates,
    'daily_sales': sales.round(0),
    'region': np.random.choice(['North','South','East','West'], n),
    'store_count': np.random.randint(40, 60, n)
})

df.to_csv('retail_sales_daily.csv', index=False)
print(f"Sales dataset created: {len(df)} days from {df['date'].min().date()} to {df['date'].max().date()}")
