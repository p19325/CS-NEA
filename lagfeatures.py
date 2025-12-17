import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
import numpy as np
import math

df = pd.read_csv('fake_bank_statement.csv')
df = df[df['Amount'] < 0]              # keep only outflow
df['Amount'] = df['Amount'].abs()      # make amounts positive
df['Date'] = pd.to_datetime(df['Date']) # ensure datetime type


# MODEL 1: Forecast-Out (long horizon)
forecast_col = 'Amount'
forecast_out = int(math.ceil(len(df) * 0.1))   # predict 10% ahead

df['label'] = df[forecast_col].shift(-forecast_out)

# drop Date so only numeric features remain
X = np.array(df.drop(['label', 'Date', 'Description', 'Balance'], axis=1))
X = preprocessing.scale(X)   # normalize
X = X[:-forecast_out]
X_lately = X[-forecast_out:]

df.dropna(inplace=True)
y = np.array(df['label'])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model_forecast = LinearRegression()
model_forecast.fit(X_train, y_train)

preds_forecast = model_forecast.predict(X_test)
rmse_forecast = np.sqrt(mean_squared_error(y_test, preds_forecast))
print("Forecast-Out RMSE:", rmse_forecast)






# MODEL 2: Lag Features (short horizon)
lags = 8
df_lags = df.copy()
lag_cols = []
for i in range(1, lags+1):
    df_lags[f'Lag{i}'] = df_lags['Amount'].shift(i)
    lag_cols.append(f'Lag{i}')

df_lags.dropna(inplace=True)

X_lag = df_lags[lag_cols].values
y_lag = df_lags['Amount'].values

X_train, X_test, y_train, y_test = train_test_split(X_lag, y_lag, test_size=0.2, shuffle=False)

model_lag = LinearRegression()
model_lag.fit(X_train, y_train)

preds_lag = model_lag.predict(X_test)
rmse_lag = np.sqrt(mean_squared_error(y_test, preds_lag))
print("Lag-Based RMSE:", rmse_lag)

