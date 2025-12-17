import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import tkinter as tk
from tkinter import filedialog
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error

df = pd.read_csv("london_fake_bank_statement.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Outflows only (positive values)
df["Outflow"] = df["Amount"].where(df["Amount"] < 0, np.nan).abs().fillna(0)

# Aggregate daily totals for outflow
outflow_daily = df.groupby("Date")["Outflow"].sum().asfreq("D", fill_value=0.0)

# --- Dynamic Autodetection and Feature Preparation (NEW LOGIC) ---

# 1. Calculate frequency and stability for each unique transaction description.
transaction_stats = df.groupby('Description')['Amount'].agg(
    count='count',
    std='std',
    mean='mean'
).reset_index()

# 2. Filter for predictive features: 
#    - High frequency (> 10 occurrences) 
#    - Low volatility (std / mean < 0.1) 
#    - Outflows only (mean < 0)
predictive_features = transaction_stats[
    (transaction_stats['count'] > 10) & \
    (transaction_stats['std'] / transaction_stats['mean'].abs() < 0.1) & \
    (transaction_stats['mean'] < 0)
]['Description'].tolist()

# 3. Manually ensure the Payday Indicator is included (since it's not a repeating outflow)
#    This covers the 'small spikes'
payday_df = df[df["Description"] == "Monthly Salary"].copy()
payday_df["Payday_Indicator"] = 1 
payday_daily = payday_df.set_index("Date")["Payday_Indicator"].asfreq("D", fill_value=0.0)
all_exog_data = [payday_daily]

# 4. Dynamically create daily time series for all auto-detected features
for desc in predictive_features:
    exog_df = df[df["Description"] == desc].copy()
    exog_df[desc] = exog_df["Amount"].abs()
    exog_daily = exog_df.set_index("Date")[desc].asfreq("D", fill_value=0.0)
    all_exog_data.append(exog_daily)

# 5. Combine the endogenous and exogenous data
combined_data = pd.concat([outflow_daily] + all_exog_data, axis=1).fillna(0)

# Get the list of dynamically created exogenous column names
exog_cols = combined_data.columns.drop('Outflow').tolist()
print(f"Dynamically detected exogenous features: {exog_cols}")

# --- Train/test split ---
split = int(len(combined_data) * 0.8)
y_train, y_test = combined_data['Outflow'].iloc[:split], combined_data['Outflow'].iloc[split:]
exog_train = combined_data[exog_cols].iloc[:split]
exog_test = combined_data[exog_cols].iloc[split:]

# --- Fit SARIMA with new exogenous features ---
model = SARIMAX(
    y_train,
    exog=exog_train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 30),
    enforce_stationarity=False,
    enforce_invertibility=False
)
results = model.fit(disp=False)

# --- Forecast ---
forecast_result = results.get_forecast(steps=len(y_test), exog=exog_test)
forecast = forecast_result.predicted_mean

# --- Evaluate Model Accuracy (NEW METRICS) ---
rmse = np.sqrt(mean_squared_error(y_test, forecast))
mae = mean_absolute_error(y_test, forecast)

print("\n--- Model Accuracy Metrics ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"AIC (Akaike Information Criterion): {results.aic:.2f}")
print(f"BIC (Bayesian Information Criterion): {results.bic:.2f}")

# --- Plot ---
plt.figure(figsize=(12, 5))
y_test.plot(label="Actual", color="blue")
forecast.plot(label="Forecast", color="red")
plt.legend()
plt.title("Outflow Forecast with Dynamically Detected Exogenous Features")
plt.show()