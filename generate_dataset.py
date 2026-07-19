import numpy as np
import pandas as pd

np.random.seed(42)

n = 3000

categories = ["Electronics", "Clothing", "Grocery", "Home & Kitchen", "Toys"]
category_base_demand = {"Electronics": 120, "Clothing": 160, "Grocery": 220,
                         "Home & Kitchen": 140, "Toys": 100}

start_date = pd.Timestamp("2024-01-01")
dates = start_date + pd.to_timedelta(np.random.randint(0, 545, n), unit="D")  # ~18 months span

store_id = np.random.randint(1, 11, n)
product_id = np.random.randint(1, 21, n)
category = np.random.choice(categories, n)
price = np.round(np.random.uniform(50, 500, n), 2)
promotion = np.random.randint(0, 2, n)
holiday = np.random.randint(0, 2, n)
day_of_week = dates.dayofweek.values
month = dates.month.values
temperature = np.round(np.random.uniform(10, 42, n), 1)
advertising_spend = np.round(np.random.uniform(0, 5000, n), 2)
previous_week_sales = np.round(np.random.uniform(50, 400, n), 1)

weekend_boost = np.where(day_of_week >= 5, 25, 0)
season_boost = np.where(np.isin(month, [10, 11, 12]), 30, 0)
category_base = np.array([category_base_demand[c] for c in category])
noise = np.random.normal(0, 15, n)

units_sold = (
    category_base
    - 0.25 * price
    + 45 * promotion
    + 35 * holiday
    + 0.01 * advertising_spend
    + 0.35 * previous_week_sales
    - 1.5 * np.abs(temperature - 24)
    + weekend_boost
    + season_boost
    + noise
)

units_sold = np.clip(units_sold, 5, None)
units_sold = np.round(units_sold, 0)

df = pd.DataFrame({
    "Date": dates,
    "Store_ID": store_id,
    "Product_ID": product_id,
    "Category": category,
    "Price": price,
    "Promotion": promotion,
    "Holiday": holiday,
    "Day_of_Week": day_of_week,
    "Month": month,
    "Temperature": temperature,
    "Advertising_Spend": advertising_spend,
    "Previous_Week_Sales": previous_week_sales,
    "Units_Sold": units_sold
}).sort_values("Date").reset_index(drop=True)

df.to_excel("retail_sales.xlsx", index=False)
df.to_csv("retail_sales.csv", index=False)
print(df.head())
print(df.shape)
