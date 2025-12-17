
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from collections import defaultdict
import warnings
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.simplefilter("ignore")


# 0. Config

CSV_FILE = "london_fake_bank_statement.csv"
RANDOM_STATE = 42
CONFIDENCE_THRESHOLD = 0.6   # for TF-IDF fallback predictions
EXOG_FEATURE_NAMES = ["Rent", "Utility Bill"]  # fixed predictable bills


# 1. Helper functions
def normalize_text(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s).upper()
    s = re.sub(r"\bCARD\b|\bPAYMENT\b|\bDIRECT DEBIT\b|\bDD\b", " ", s)
    s = re.sub(r"\d{3,}", " ", s)
    s = re.sub(r"[^A-Z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def rules_categorize(description: str) -> str:
    desc = str(description).upper()
    if 'RENT PAYMENT' in desc:
        return 'Rent'
    if 'UTILITY BILL' in desc or 'WATER' in desc or 'GAS' in desc or 'ELECTRIC' in desc:
        return 'Utility Bill'
    if 'MONTHLY SALARY' in desc or 'PAYROLL' in desc:
        return 'Income'
    if any(k in desc for k in ['TESCO','SAINSBURYS','ALDI','LIDL','MORRISONS','SUPERMARKET']):
        return 'Food & Groceries'
    if any(k in desc for k in ['MCDONALDS','PIZZA','NANDO','EAT','PRET','STARBUCKS']):
        return 'Eating Out'
    if any(k in desc for k in ['NETFLIX','SPOTIFY','CINEMA','GAME']):
        return 'Entertainment'
    if any(k in desc for k in ['UBER','TFL','TUBE','OYSTER','TRAIN','BUS']):
        return 'Transport'
    if any(k in desc for k in ['LOAN','CREDIT CARD','CARD PAYMENT']):
        return 'Debt Payment'
    if 'ATM' in desc or 'WITHDRAWAL' in desc:
        return 'Cash'
    return 'Miscellaneous'

# -----------------------------
# 2. Load CSV and train TF-IDF classifier
# -----------------------------
print("Loading CSV and training TF-IDF classifier...")
df = pd.read_csv(CSV_FILE, parse_dates=["Date"])
df["DescNorm"] = df["Description"].fillna("").apply(normalize_text)
X = df["DescNorm"]
y = df["Category"].astype(str)

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

clf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1,2), min_df=2)),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])
clf_pipeline.fit(X_tr, y_tr)

# Validation
y_pred = clf_pipeline.predict(X_val)
probs = clf_pipeline.predict_proba(X_val).max(axis=1)
print("Classifier accuracy:", accuracy_score(y_val, y_pred))
print("Classification report:\n", classification_report(y_val, y_pred, zero_division=0))

# -----------------------------
# 3. Hybrid categorisation (rules + TF-IDF)
# -----------------------------
df["RuleCategory"] = df["Description"].apply(rules_categorize)
mask_misc = df["RuleCategory"] == "Miscellaneous"
if mask_misc.any():
    df.loc[mask_misc, "DescNorm"] = df.loc[mask_misc, "Description"].apply(normalize_text)
    pred_probs = clf_pipeline.predict_proba(df.loc[mask_misc, "DescNorm"])
    pred_labels = clf_pipeline.classes_[pred_probs.argmax(axis=1)]
    max_probs = pred_probs.max(axis=1)
    df.loc[mask_misc, "Category"] = np.where(max_probs >= CONFIDENCE_THRESHOLD,
                                             pred_labels,
                                             "Miscellaneous")
else:
    df["Category"] = df["RuleCategory"]
df.loc[df["Amount"] > 0, "Category"] = "Income"


# 4. Prepare SARIMAX time series

df["Outflow"] = df["Amount"].where(df["Amount"] < 0, 0).abs()
daily_index = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
outflow_daily = df.groupby(df["Date"].dt.normalize())["Outflow"].sum().reindex(daily_index, fill_value=0.0)

payday_daily = (df[df["Category"]=="Income"].groupby(df["Date"].dt.normalize())["Amount"]
                .count().reindex(daily_index, fill_value=0)).apply(lambda v: 1 if v>0 else 0)

desc_stats = df[df["Amount"]<0].groupby("Description")["Amount"].agg(['count','mean','std']).reset_index()
desc_stats['cv'] = desc_stats['std'].abs() / desc_stats['mean'].abs().replace({0: np.nan})
predictive_features = desc_stats[(desc_stats['count']>6) & (desc_stats['cv']<0.12) & (desc_stats['mean']<0)]['Description'].tolist()

exog_series = {"Payday_Indicator": payday_daily}
for desc in predictive_features:
    col_name = re.sub(r"[^A-Za-z0-9_]", "_", desc).strip("_")[:50]
    s = df[df["Description"]==desc].groupby(df["Date"].dt.normalize())["Amount"].sum().abs()
    exog_series[col_name] = s.reindex(daily_index, fill_value=0.0)

exog_df = pd.DataFrame(exog_series, index=daily_index)
exog_df = exog_df.loc[:, exog_df.var()>0]

combined = pd.concat([outflow_daily.rename("Outflow"), exog_df], axis=1).fillna(0.0)

# 5. Interactive SARIMAX retraining
def train_sarimax(y_train, y_test, exog_train=None, exog_test=None, max_p=2, max_q=2, m=30):
    model_auto = pm.auto_arima(y_train,
                               exog=exog_train if exog_train.shape[1]>0 else None,
                               start_p=0, max_p=max_p,
                               start_q=0, max_q=max_q,
                               m=m, seasonal=True, stepwise=True,
                               suppress_warnings=True, error_action='ignore', trace=False)
    sarimax_model = SARIMAX(y_train,
                            exog=exog_train if exog_train.shape[1]>0 else None,
                            order=model_auto.order,
                            seasonal_order=model_auto.seasonal_order,
                            enforce_stationarity=False,
                            enforce_invertibility=False).fit(disp=False)
    
    forecast = sarimax_model.get_forecast(steps=len(y_test),
                                          exog=exog_test if exog_test.shape[1]>0 else None).predicted_mean
    rmse = np.sqrt(mean_squared_error(y_test, forecast))
    mae = mean_absolute_error(y_test, forecast)
    
    return sarimax_model, forecast, rmse, mae, model_auto.order, model_auto.seasonal_order

split_idx = int(len(combined)*0.7)
y_train = combined["Outflow"].iloc[:split_idx]
y_test = combined["Outflow"].iloc[split_idx:]
exog_train = combined.drop(columns="Outflow").iloc[:split_idx]
exog_test = combined.drop(columns="Outflow").iloc[split_idx:]

satisfied = False
while not satisfied:
    sarimax_model, forecast, rmse, mae, order, seasonal_order = train_sarimax(y_train, y_test, exog_train, exog_test)
    print(f"\nRMSE={rmse:.2f}, MAE={mae:.2f}")
    print(f"SARIMAX order={order}, seasonal_order={seasonal_order}")
    
    plt.figure(figsize=(12,5))
    y_test.plot(label="Actual Outflow")
    forecast.plot(label="Forecast", color="red")
    plt.legend()
    plt.title("Outflow: Actual vs Forecast (Test Set)")
    plt.show()
    
    user_input = input("Satisfied with the model? (y/n): ").strip().lower()
    if user_input=='y':
        satisfied=True
    else:
        try:
            max_p = int(input("Enter max_p (default 2): "))
            max_q = int(input("Enter max_q (default 2): "))
            m = int(input("Enter seasonal period m (default 7): "))
        except:
            max_p, max_q, m = 2,2,7
        print("Retraining with new parameters...")


# 6. Final forecast on remaining 25% of total time

forecast_horizon = int(len(combined)*0.25)
full_y = combined["Outflow"]
full_exog = combined.drop(columns="Outflow")

final_model = SARIMAX(full_y,
                      exog=full_exog if full_exog.shape[1]>0 else None,
                      order=order,
                      seasonal_order=seasonal_order,
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False)

future_forecast = final_model.get_forecast(steps=forecast_horizon,
                                           exog=full_exog.iloc[-forecast_horizon:] if full_exog.shape[1]>0 else None).predicted_mean

plt.figure(figsize=(12,5))
plt.plot(range(len(full_y)), full_y, label="Historical Outflow")
plt.plot(range(len(full_y), len(full_y)+forecast_horizon), future_forecast, label="Future Forecast", color="red")
plt.legend()
plt.title(f"Forecast for next {forecast_horizon} days")
plt.show()


# 7. Predicted future spending pie chart

train_df = df[df["Date"] <= df["Date"].iloc[split_idx-1]]
category_sums = train_df.groupby("Category")["Outflow"].sum()

baseline_categories = category_sums.index.difference(EXOG_FEATURE_NAMES + ["Income"])
baseline_total = category_sums[baseline_categories].sum()
baseline_proportions = category_sums[baseline_categories] / baseline_total

predicted_total_future = future_forecast.sum()
predicted_baseline_sums = baseline_proportions * predicted_total_future

predicted_exog_sums = {}
for feat in EXOG_FEATURE_NAMES:
    if feat in exog_df.columns:
        predicted_exog_sums[feat] = exog_df[feat].iloc[-forecast_horizon:].sum()

pie_data = predicted_baseline_sums.to_dict()
for k, v in predicted_exog_sums.items():
    pie_data[k] = v

plt.figure(figsize=(8,8))
plt.pie(pie_data.values(), labels=pie_data.keys(),
        autopct=lambda p: f"${p*predicted_total_future/100:.0f}\n({p:.1f}%)",
        startangle=90, pctdistance=0.7)
plt.axis('equal')
plt.title(f"Predicted Spending Breakdown for next {forecast_horizon} days", fontsize=14)
plt.show()
