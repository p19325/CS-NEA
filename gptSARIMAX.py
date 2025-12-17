#combined_pipeline_with_tfidf_and_sarimax.py
import os
import re
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.exceptions import ConvergenceWarning
import pmdarima as pm

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", FutureWarning)

# ---------------------
# 0. Config
# ---------------------
TRAINING_CSV = "london_fake_bank_statement.csv"   # your labelled file
ORIGINAL_STATEMENT_CSV = "london_fake_bank_statement.csv"  # same file used as full dataset here
RANDOM_STATE = 42


# 1. Helper: normaliser for descriptions
def normalize_text(s: str) -> str:
    """Simple merchant normaliser: uppercase, remove card IDs/tokens, digits, extra spaces."""
    if pd.isna(s):
        return ""
    s = str(s).upper()
    # Remove common noisy tokens like card IDs, long numbers, punctuation
    s = re.sub(r"\bCARD\b|\bPAYMENT\b|\bDIRECT DEBIT\b|\bDD\b", " ", s)
    s = re.sub(r"\d{3,}", " ", s)         # remove long numeric sequences
    s = re.sub(r"[^A-Z\s]", " ", s)       # keep letters and spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


# 2. Deterministic rules 
def rules_categorize(description: str) -> str:
    desc = str(description).upper()
    if 'RENT PAYMENT' in desc:
        return 'Rent'
    if 'UTILITY BILL' in desc or 'WATER' in desc or 'ELECTRIC' in desc or 'GAS' in desc:
        return 'Utility Bill'
    if 'MONTHLY SALARY' in desc or 'PAYROLL' in desc or 'EMPLOYER TRANSFER' in desc:
        return 'Income'
    if any(k in desc for k in ['TESCO', 'SAINSBURYS', 'ALDI', 'LIDL', 'MORRISONS', 'SUPERMARKET']):
        return 'Food & Groceries'
    if any(k in desc for k in ['MCDONALDS', 'PIZZA', 'NANDO', 'EAT', 'PRET', 'STARBUCKS']):
        return 'Eating Out'
    if any(k in desc for k in ['NETFLIX', 'SPOTIFY', 'CINEMA', 'GAME']):
        return 'Entertainment'
    if any(k in desc for k in ['UBER', 'TFL', 'TUBE', 'OYSTER', 'TRAIN', 'BUS']):
        return 'Transport'
    if any(k in desc for k in ['LOAN', 'CREDIT CARD', 'CREDITCARD', 'CREDITCARD PAYMENT', 'CARD PAYMENT']):
        return 'Debt Payment'
    if 'ATM' in desc or 'WITHDRAWAL' in desc:
        return 'Cash'
    return 'Miscellaneous'


# 3. Load labelled CSV and train TF-IDF classifier
print("Loading labelled CSV and training TF-IDF classifier...")
df_train_labels = pd.read_csv(TRAINING_CSV, parse_dates=["Date"])

# Ensure columns exist
required_cols = {"Date", "Amount", "Description", "Category"}
if not required_cols.issubset(set(df_train_labels.columns)):
    raise ValueError(f"Training CSV must contain columns: {required_cols} (found {set(df_train_labels.columns)})")

# Prepare text and labels
df_train_labels["DescNorm"] = df_train_labels["Description"].fillna("").apply(normalize_text)
X = df_train_labels["DescNorm"]
y = df_train_labels["Category"].astype(str)

# Train/test split for classifier validation
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

# Build simple TF-IDF + Logistic Regression pipeline
clf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

clf_pipeline.fit(X_tr, y_tr)

# Evaluation
y_pred = clf_pipeline.predict(X_val)
print("Classifier validation accuracy:", accuracy_score(y_val, y_pred))
print("Classification report:\n", classification_report(y_val, y_pred, zero_division=0))

# ---------------------
# 4. Load full bank statement (use same file here; replace name if different)
# ---------------------
print("Loading full bank statement for forecasting pipeline...")
df = pd.read_csv(ORIGINAL_STATEMENT_CSV, parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Ensure Outflow column (use absolute value of negative amounts)
# We'll treat negative amounts as outflows, positive as incomes
df["Outflow"] = df["Amount"].where(df["Amount"] < 0, 0.0).abs()

# Assign categories using hybrid approach: rules first, then ML for 'Miscellaneous'
print("Applying hybrid categorisation (rules -> TF-IDF fallback)...")
df["RuleCategory"] = df["Description"].apply(rules_categorize)
# For rows labelled Miscellaneous by rules, use ML prediction
mask_misc = df["RuleCategory"] == "Miscellaneous"
if mask_misc.any():
    df.loc[mask_misc, "DescNorm"] = df.loc[mask_misc, "Description"].fillna("").apply(normalize_text)
    # Predict probabilities and choose label; can apply threshold for low-confidence if wanted
    preds = clf_pipeline.predict(df.loc[mask_misc, "DescNorm"])
    df.loc[mask_misc, "MLCategory"] = preds
else:
    df["MLCategory"] = np.nan

# Compose final Category: rules where not Miscellaneous, otherwise model
df["Category"] = df["RuleCategory"]
df.loc[mask_misc, "Category"] = df.loc[mask_misc, "MLCategory"]

# Make sure Income rows get Category 'Income' even if ML misclassifies
income_mask = df["Amount"] > 0
df.loc[income_mask, "Category"] = "Income"

# ---------------------
# 5. Prepare time series: aggregate daily outflows and construct exogenous features
# ---------------------
print("Preparing daily series and detecting exogenous (predictive fixed) descriptions...")

# Daily total outflow (endogenous)
daily_index = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
outflow_daily = df.groupby(df["Date"].dt.normalize())["Outflow"].sum().reindex(daily_index, fill_value=0.0)
outflow_daily.index.name = "Date"
outflow_daily = outflow_daily.asfreq("D", fill_value=0.0)

# Create a payday indicator (Income) aggregated daily
payday_daily = (df[df["Category"] == "Income"].groupby(df["Date"].dt.normalize())["Amount"]
                .count().reindex(daily_index, fill_value=0).astype(float))
payday_daily = payday_daily.apply(lambda v: 1.0 if v > 0 else 0.0)
payday_daily.index = daily_index

# Heuristic: detect predictable recurring negative descriptions (rent, subscriptions, utilities)
desc_stats = df[df["Amount"] < 0].groupby("Description")["Amount"].agg(count="count", mean="mean", std="std").reset_index()
# safe ratio: avoid division by zero
desc_stats["cv"] = desc_stats["std"].abs() / desc_stats["mean"].abs().replace({0: np.nan})
predictive_mask = (desc_stats["count"] > 6) & (desc_stats["cv"] < 0.12) & (desc_stats["mean"] < 0)
predictive_features = desc_stats.loc[predictive_mask, "Description"].tolist()

# Build exogenous DataFrame by adding payday + each predictive_desc as a daily series
exog_series = {"Payday_Indicator": payday_daily}
for desc in predictive_features:
    col_name = re.sub(r"[^A-Za-z0-9_]", "_", desc).strip("_")[:50]
    # sum of absolute amounts per day for that description
    s = (df[df["Description"] == desc].groupby(df["Date"].dt.normalize())["Amount"].sum()
         .abs().reindex(daily_index, fill_value=0.0))
    exog_series[col_name] = s.astype(float)

exog_df = pd.DataFrame(exog_series, index=daily_index).fillna(0.0)

# Drop any constant columns (zero variance) to help auto_arima
exog_df = exog_df.loc[:, exog_df.var() > 0.0]

# ---------------------
# 6. Train/test split for time series
# ---------------------
combined = pd.concat([outflow_daily.rename("Outflow"), exog_df], axis=1).fillna(0.0)

split_idx = int(len(combined) * 0.8)
y_train = combined["Outflow"].iloc[:split_idx]
y_test = combined["Outflow"].iloc[split_idx:]
exog_train = combined.drop(columns="Outflow").iloc[:split_idx]
exog_test = combined.drop(columns="Outflow").iloc[split_idx:]

# Basic check
if len(y_train) < 30:
    raise ValueError("Not enough training days for time series (need >30).")

# ---------------------
# 7. Auto-ARIMA parameter search (robustified)
# ---------------------
print("Running auto_arima to select SARIMAX orders (this may take a bit)...")
try:
    model_auto = pm.auto_arima(
        y_train,
        exog=exog_train if exog_train.shape[1] > 0 else None,
        start_p=0, max_p=2,
        start_q=0, max_q=2,
        m=30,                 
        d=None, D=None,
        seasonal=True,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        trace=False
    )
    best_order = model_auto.order
    best_seasonal_order = model_auto.seasonal_order
    print("Auto-ARIMA chose order:", best_order, "seasonal_order:", best_seasonal_order)
except Exception as e:
    print("auto_arima failed or was unstable; falling back to a conservative default SARIMAX order. Error:", e)
    best_order = (1, 1, 1)
    best_seasonal_order = (1, 1, 1, 30)

# ---------------------
# 8. Fit final SARIMAX (use exog if available)
# ---------------------
print("Fitting SARIMAX with chosen orders...")
sarimax_kwargs = {
    "order": best_order,
    "seasonal_order": best_seasonal_order,
    "enforce_stationarity": False,
    "enforce_invertibility": False
}
model = SARIMAX(y_train, exog=(exog_train if exog_train.shape[1] > 0 else None), **sarimax_kwargs)
results = model.fit(disp=False)

# Forecast
steps = len(y_test)
forecast_result = results.get_forecast(steps=steps, exog=(exog_test if exog_test.shape[1] > 0 else None))
forecast = forecast_result.predicted_mean

# ---------------------
# 9. Metrics + Plots
# ---------------------
from sklearn.metrics import mean_squared_error, mean_absolute_error
rmse = np.sqrt(mean_squared_error(y_test, forecast))
mae = mean_absolute_error(y_test, forecast)

print("\n--- SARIMAX Metrics ---")
print(f"RMSE: {rmse:.2f}    MAE: {mae:.2f}")
print(f"AIC: {results.aic:.2f}    BIC: {results.bic:.2f}")

plt.figure(figsize=(12, 5))
y_test.plot(label="Actual Outflow")
forecast.plot(label="Forecast")
plt.legend()
plt.title("Outflow: Actual vs Forecast")
plt.show()

# ---------------------
# 10. Pie chart breakdown (forecast decomposition using categories)
# ---------------------
print("Building spending breakdown pie chart from forecast and historical proportions...")

# A: predicted exogenous spending sum (from exog_test) for columns that map to categories "Rent" or "Utility Bill"
# Map exog column names back to descriptions where possible - we used cleaned names earlier
exog_col_sum = 0.0
pie_chart_data = defaultdict(float)

# Sum historical spending by category (exclude Income)
hist = df[df["Category"] != "Income"].copy()
category_spending_hist = hist.groupby("Category")["Outflow"].sum()

# If we have exogenous columns, try to attribute them to fixed categories
for col in exog_df.columns:
    # Heuristic attribution: if the column name contains RENT or WATER or GAS treat accordingly
    if "RENT" in col.upper():
        pie_chart_data["Rent"] += exog_test[col].sum()
    elif any(token in col.upper() for token in ["WATER", "GAS", "ELECTRIC", "UTILITY"]):
        pie_chart_data["Utility Bill"] += exog_test[col].sum()
    else:
        exog_col_sum += exog_test[col].sum()

predicted_total = forecast.sum()
predicted_baseline = max(0.0, predicted_total - exog_col_sum - pie_chart_data.get("Rent", 0) - pie_chart_data.get("Utility Bill", 0))

# Use historical proportions of discretionary categories to split baseline
baseline_hist = category_spending_hist.drop(labels=[k for k in ["Rent", "Utility Bill", "Income"] if k in category_spending_hist.index], errors='ignore')
if baseline_hist.sum() > 0:
    baseline_props = (baseline_hist / baseline_hist.sum())
    for cat, prop in baseline_props.items():
        pie_chart_data[cat] += predicted_baseline * prop
else:
    # fallback: map top categories evenly
    unique_cats = ["Food & Groceries", "Transport", "Eating Out", "Entertainment", "Shopping", "Miscellaneous"]
    for cat in unique_cats:
        pie_chart_data[cat] += predicted_baseline / len(unique_cats)

# Add any exogenous named categories that we haven't included already using historical if needed
for cat, val in category_spending_hist.items():
    if cat not in pie_chart_data and val > 0:
        pie_chart_data[cat] += val / 365.0 * len(y_test)  # rough estimate

# Plot Pie Chart
fig, ax = plt.subplots(figsize=(8, 8))
cats = list(pie_chart_data.keys())
vals = list(pie_chart_data.values())
ax.pie(vals, labels=cats, autopct=lambda p: f'${p*sum(vals)/100:.0f}\n({p:.1f}%)', startangle=90, pctdistance=0.7, textprops={'fontsize': 9})
ax.axis("equal")
plt.title(f"Forecasted Spending Breakdown ({len(y_test)} days) — Total: ${sum(vals):.0f}")
plt.show()

print("Done.")
