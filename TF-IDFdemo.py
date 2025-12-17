import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

# -------------------------------
# 1. Sample transactions dataset
# -------------------------------
data = {
    "Date": [
        "2024-01-05","2024-01-15","2024-01-20",
        "2024-02-02","2024-02-10","2024-02-18",
        "2024-03-05","2024-03-12","2024-03-25"
    ],
    "Description": [
        "Tesco Supermarket", "Uber Trip London", "Netflix Subscription",
        "Sainsbury's Grocery", "Trainline Ticket", "E.ON Energy Bill",
        "Tesco Express", "Uber Rideshare", "Amazon Purchase"
    ],
    "Amount": [-50, -20, -12, -60, -30, -45, -40, -22, -100]  # negative = outflow
}

df = pd.DataFrame(data)
df["Date"] = pd.to_datetime(df["Date"])

# -------------------------------
# 2. Train classifier (toy example)
# -------------------------------
categories = ["Groceries","Transport","Entertainment","Utilities","Shopping"]
labels = ["Groceries","Transport","Entertainment","Groceries","Transport","Utilities","Groceries","Transport","Shopping"]
df["Category"] = labels  # Normally you'd train ML model, here we pre-label for demo

# -------------------------------
# 3. Aggregate by month & category
# -------------------------------
df["Month"] = df["Date"].dt.to_period("M")
monthly = df.groupby(["Month","Category"])["Amount"].sum().unstack(fill_value=0)

print("Monthly Spend by Category:")
print(monthly)

# -------------------------------
# 4. Fit SARIMAX on one category
# -------------------------------
# Example: Forecast groceries spending
groceries = monthly["Groceries"]

# Define SARIMAX model (p,d,q) x (P,D,Q,s)
model = ARIMA(groceries, order=(1,1,1))
results = model.fit()

# Forecast next 3 months
forecast = results.get_forecast(steps=3)
pred = forecast.predicted_mean
conf = forecast.conf_int()

# -------------------------------
# 5. Plot results
# -------------------------------
plt.figure(figsize=(8,4))
plt.plot(groceries.index.to_timestamp(), groceries, label="Observed")
plt.plot(pred.index.to_timestamp(), pred, label="Forecast", color="red")
plt.fill_between(pred.index.to_timestamp(),
                 conf.iloc[:,0], conf.iloc[:,1], color="pink", alpha=0.3)
plt.legend()
plt.title("Groceries Spending Forecast")
plt.show()
