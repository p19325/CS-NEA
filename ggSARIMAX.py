import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
from collections import defaultdict
import pmdarima as pm 

# --- 1. SIMULATED TF-IDF CLASSIFIER FUNCTION ---
# Simulates classifying transactions based on common keywords.
def categorize_transaction(description):
    desc = str(description).upper()
    
    # 1. Fixed/Exogenous Categories 
    if 'RENT PAYMENT' in desc:
        return 'Rent'
    if 'UTILITY BILL' in desc:
        return 'Utility Bill'
    if 'MONTHLY SALARY' in desc:
        return 'Income'
    
    # 2. Discretionary/Baseline Categories
    if any(keyword in desc for keyword in ['TESCO', 'SAINSBURYS', 'SUPERSTORE', 'MCDONALDS']):
        return 'Food & Groceries'
    if any(keyword in desc for keyword in ['NETFLIX', 'SPOTIFY', 'CINEMA', 'GAME']):
        return 'Entertainment'
    if any(keyword in desc for keyword in ['UBER', 'BUS', 'TRANSPORT', 'TUBE']):
        return 'Transport'
    if any(keyword in desc for keyword in ['LOAN', 'CREDIT CARD']):
        return 'Debt Payment'
    
    return 'Miscellaneous'


# --- 2. DATA LOADING AND EXOGENOUS FEATURE PREPARATION ---

# Load and preprocess
df = pd.read_csv("fake_bank_statement.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")
df["Outflow"] = df["Amount"].where(df["Amount"] < 0, np.nan).abs().fillna(0)
outflow_daily = df.groupby("Date")["Outflow"].sum().asfreq("D", fill_value=0.0)

# Apply the categorization function to the full DataFrame
df['Category'] = df['Description'].apply(categorize_transaction)

# Define fixed bills for pie chart calculation
EXOG_FEATURE_NAMES = ['Rent', 'Utility Bill'] 

# --- Dynamic Autodetection of Exogenous Features ---
transaction_stats = df.groupby('Description')['Amount'].agg(count='count', std='std', mean='mean').reset_index()

predictive_features = transaction_stats[
    (transaction_stats['count'] > 10) & \
    (transaction_stats['std'] / transaction_stats['mean'].abs() < 0.1) & \
    (transaction_stats['mean'] < 0)
]['Description'].tolist()

payday_df = df[df["Description"] == "Monthly Salary"].copy()
payday_df["Payday_Indicator"] = 1 
payday_daily = payday_df.set_index("Date")["Payday_Indicator"].asfreq("D", fill_value=0.0)
all_exog_data = [payday_daily]

exog_col_map = {}
for desc in predictive_features:
    col_name = desc.replace(' ', '_').replace('-', '_').replace('/', '_').strip()
    exog_col_map[desc] = col_name
    exog_df = df[df["Description"] == desc].copy()
    exog_df[col_name] = exog_df["Amount"].abs()
    exog_daily = exog_df.set_index("Date")[col_name].asfreq("D", fill_value=0.0)
    all_exog_data.append(exog_daily)

combined_data = pd.concat([outflow_daily] + all_exog_data, axis=1).fillna(0)
exog_cols = combined_data.columns.drop('Outflow').tolist()

# --- Train/test split ---
split = int(len(combined_data) * 0.8)
y_train, y_test = combined_data['Outflow'].iloc[:split], combined_data['Outflow'].iloc[split:]
exog_train = combined_data[exog_cols].iloc[:split]
exog_test = combined_data[exog_cols].iloc[split:]


# --- 3. AUTOMATIC PARAMETER SELECTION (auto_arima) ---

print("--- Starting Auto-ARIMA Parameter Search ---")
# auto_arima intelligently searches for the best combination of p, d, q, P, D, Q 
# using the lowest AIC (Akaike Information Criterion) as the score.
# We set m=30 for a monthly seasonality in daily data.

model_auto = pm.auto_arima(
    y_train,                  # Endogenous variable
    exog=exog_train,          # Exogenous variables
    start_p=0, max_p=2,       # Limit p search
    start_q=0, max_q=2,       # Limit q search
    m=30,                     # Seasonal period (30 days/monthly)
    d=None, D=None,           # Let auto_arima determine differencing
    seasonal=True,            # Enable seasonal search
    stepwise=True,            # Use the faster stepwise approach
    suppress_warnings=True,
    error_action='ignore',
    trace=True                # Show the search results
)

best_order = model_auto.order
best_seasonal_order = model_auto.seasonal_order
print(f"\n✅ Best Non-Seasonal Order: {best_order}")
print(f"✅ Best Seasonal Order: {best_seasonal_order}")

# --- 4. SARIMAX MODEL FITTING with OPTIMAL PARAMETERS ---

# Use the parameters found by auto_arima for the final SARIMAX model
results = SARIMAX(
    y_train,
    exog=exog_train,
    order=best_order,
    seasonal_order=best_seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
).fit(disp=False)

# Forecast
forecast_result = results.get_forecast(steps=len(y_test), exog=exog_test)
forecast = forecast_result.predicted_mean


# --- 5. ACCURACY METRICS & LINE GRAPH OUTPUT ---

rmse = np.sqrt(mean_squared_error(y_test, forecast))
mae = mean_absolute_error(y_test, forecast)

print("\n--- Model Accuracy Metrics (Final Optimized Model) ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"Mean Absolute Error (MAE): ${mae:.2f}")
print(f"AIC (Akaike Information Criterion): {results.aic:.2f}")
print(f"BIC (Bayesian Information Criterion): {results.bic:.2f}")

plt.figure(figsize=(12, 5))
y_test.plot(label="Actual Outflow", color="blue")
forecast.plot(label="Forecasted Outflow", color="red")
plt.legend()
plt.title("Total Outflow Forecast (Auto-ARIMA Optimized)")
plt.show()

# --- 6. FORECAST DECOMPOSITION AND PIE CHART OUTPUT ---

# A. Calculate total predicted Exogenous/Fixed Spending 
exog_cols_sum = [col for col in exog_cols if col != 'Payday_Indicator']
predicted_exog_dollars = exog_test[exog_cols_sum].sum().sum()

# B. Calculate total Predicted Baseline/Discretionary Spending
predicted_total_sum = forecast.sum()
predicted_baseline_sum = max(0, predicted_total_sum - predicted_exog_dollars) 

# C. Calculate Historical Baseline Proportions (from categorized training data)
df_train = df.iloc[:split]
category_spending = df_train[df_train['Category'] != 'Income'].groupby('Category')['Outflow'].sum()
historical_fixed_bills = category_spending[category_spending.index.isin(EXOG_FEATURE_NAMES)].sum()
historical_baseline_spending = category_spending.sum() - historical_fixed_bills
baseline_categories = category_spending.index.difference(EXOG_FEATURE_NAMES)
baseline_proportions = category_spending[baseline_categories] / historical_baseline_spending

# D. Final Pie Chart Data Structure
pie_chart_data = defaultdict(float)

# Add the Fixed Bills (Exogenous Forecast)
for desc, col_name in exog_col_map.items():
    if categorize_transaction(desc) in EXOG_FEATURE_NAMES:
        pie_chart_data[categorize_transaction(desc)] += exog_test[col_name].sum()

# Add the Discretionary Categories (Baseline Forecast multiplied by historical proportions)
for category, proportion in baseline_proportions.items():
    pie_chart_data[category] += predicted_baseline_sum * proportion

# E. Plot the Pie Chart
fig, ax = plt.subplots(figsize=(10, 10))
categories = list(pie_chart_data.keys())
values = list(pie_chart_data.values())

ax.pie(values, labels=categories, autopct=lambda p: f'${p*sum(values)/100:.0f}\n({p:.1f}%)', 
       startangle=90, textprops={'fontsize': 10}, pctdistance=0.7)
ax.axis('equal')
plt.title(f"Forecasted Spending Breakdown Over {len(y_test)} Days (Total: ${sum(values):.0f})", fontsize=14)
plt.show()