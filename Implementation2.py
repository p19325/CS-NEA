import pandas as pd                                  # Data manipulation and analysis
import numpy as np                                   # Numerical operations
import matplotlib.pyplot as plt                      # Plotting graphs
from statsmodels.tsa.statespace.sarimax import SARIMAX  # SARIMAX time series model
import tkinter as tk                                 # GUI framework
from tkinter import filedialog                       # File selection dialog
import os                                            # Operating system utilities
from sklearn.metrics import mean_squared_error, mean_absolute_error  # Accuracy metrics

df = pd.read_csv("london_fake_bank_statement.csv")   # Load bank statement data
df["Date"] = pd.to_datetime(df["Date"])              # Convert Date column to datetime
df = df.sort_values("Date")                          # Sort transactions chronologically

df["Outflow"] = df["Amount"].where(df["Amount"] < 0, np.nan).abs().fillna(0)  # Keep expenses only and make positive

outflow_daily = df.groupby("Date")["Outflow"].sum().asfreq("D", fill_value=0.0)  # Aggregate daily outflows

transaction_stats = df.groupby('Description')['Amount'].agg(  # Compute transaction statistics
    count='count',                                             # Number of occurrences
    std='std',                                                 # Volatility of amounts
    mean='mean'                                                # Average transaction value
).reset_index()                                                # Reset index to column format

predictive_features = transaction_stats[                        # Select stable, frequent outflows
    (transaction_stats['count'] > 10) &
    (transaction_stats['std'] / transaction_stats['mean'].abs() < 0.1) &
    (transaction_stats['mean'] < 0)
]['Description'].tolist()                                       # Convert descriptions to list

payday_df = df[df["Description"] == "Monthly Salary"].copy()    # Extract salary transactions
payday_df["Payday_Indicator"] = 1                               # Create binary payday indicator
payday_daily = payday_df.set_index("Date")["Payday_Indicator"].asfreq("D", fill_value=0.0)  # Daily payday series
all_exog_data = [payday_daily]                                  # Initialise list of exogenous variables

for desc in predictive_features:                                # Loop through detected features
    exog_df = df[df["Description"] == desc].copy()              # Filter transactions by description
    exog_df[desc] = exog_df["Amount"].abs()                     # Convert amounts to positive
    exog_daily = exog_df.set_index("Date")[desc].asfreq("D", fill_value=0.0)  # Daily aggregation
    all_exog_data.append(exog_daily)                             # Add to exogenous list

combined_data = pd.concat([outflow_daily] + all_exog_data, axis=1).fillna(0)  # Combine all data

exog_cols = combined_data.columns.drop('Outflow').tolist()      # Store exogenous column names
print(f"Dynamically detected exogenous features: {exog_cols}")  # Display selected features

split = int(len(combined_data) * 0.8)                            # Define 80/20 split index
y_train = combined_data['Outflow'].iloc[:split]                 # Training target variable
y_test = combined_data['Outflow'].iloc[split:]                  # Testing target variable
exog_train = combined_data[exog_cols].iloc[:split]              # Training exogenous data
exog_test = combined_data[exog_cols].iloc[split:]               # Testing exogenous data

model = SARIMAX(                                                 # Initialise SARIMAX model
    y_train,                                                     # Dependent variable
    exog=exog_train,                                             # Exogenous regressors
    order=(1, 1, 1),                                             # ARIMA(p,d,q) parameters
    seasonal_order=(1, 1, 1, 30),                                # Monthly seasonality
    enforce_stationarity=False,                                  # Allow non-stationary series
    enforce_invertibility=False                                  # Allow non-invertible models
)

results = model.fit(disp=False)                                  # Fit the model

forecast_result = results.get_forecast(steps=len(y_test), exog=exog_test)  # Generate forecast
forecast = forecast_result.predicted_mean                        # Extract predicted values

rmse = np.sqrt(mean_squared_error(y_test, forecast))             # Compute RMSE
mae = mean_absolute_error(y_test, forecast)                      # Compute MAE

print("\n--- Model Accuracy Metrics ---")                         
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")             
print(f"Mean Absolute Error (MAE): ${mae:.2f}")                   
print(f"AIC (Akaike Information Criterion): {results.aic:.2f}")  
print(f"BIC (Bayesian Information Criterion): {results.bic:.2f}")

plt.figure(figsize=(12, 5))                                      # Create figure
y_test.plot(label="Actual", color="blue")                        # Plot actual values
forecast.plot(label="Forecast", color="red")                    # Plot forecast
plt.legend()                                                     # Show legend
plt.title("Outflow Forecast with Dynamically Detected Exogenous Features")  # Add title
plt.show()                                                       # Display plot
