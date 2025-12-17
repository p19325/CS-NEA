'''
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import numpy as np

# Load data
df = pd.read_csv("fake_bank_statement.csv")
df = df[df['Amount'] < 0]
df['Amount'] = df['Amount'].abs()

# Use the Amount column as a time series
ts = df['Amount'].values  

# Train/test split (80% train, 20% test)
train_size = int(len(ts) * 0.8)
train, test = ts[:train_size], ts[train_size:]

# Fit ARIMA model
# Order (p,d,q) = (lags, differencing, moving average)
# Start with something simple like (5,1,0)
model = ARIMA(train, order=(5,1,0))
model_fit = model.fit()

# Forecast
forecast = model_fit.forecast(steps=len(test))

# Evaluate RMSE
rmse = np.sqrt(mean_squared_error(test, forecast))
print("Test RMSE:", rmse)

# Optional: Compare predictions vs actuals
import matplotlib.pyplot as plt
plt.plot(test, label="Actual")
plt.plot(forecast, label="Forecast", color="red")
plt.legend()
plt.show()
'''

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA

df = pd.read_csv('fake_bank_statement.csv')
df = df[df['Amount'] < 0]
df['Amount'] = df['Amount'].abs()
amounts = df['Amount']

def predictions(df):
    df = df.copy()
    df['LogAmount'] = np.log(df['Amount'])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # 1 row, 2 columns
    df['Amount'].plot(ax=axes[0], title='Before Log')
    df['LogAmount'].plot(ax=axes[1], title='After Log')
    plt.tight_layout() 
    plt.show()

predictions(df)
df['LogAmount'] = np.log(df['Amount'])
logamounts = df['LogAmount']

X = int(len(logamounts) * 0.8)
df_train = logamounts.iloc[:X]
df_test = logamounts.iloc[X:]

adf_test = adfuller(df_train)
print(f'p-value: {adf_test[1]}')      #Output: p-value: 4.8340937987388205e-29

df_train_diff = df_train.diff().dropna()
df_train_diff.plot()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12,4))
plot_acf(df_train_diff, lags=40, ax=axes[0])
axes[0].set_title("ACF of Train Data")

plot_pacf(df_train_diff, lags=40, ax=axes[1])
axes[1].set_title("PACF of Train Data")

plt.show()


model = ARIMA(df_train, order=(1, 1, 1))
model_fit = model.fit()

forecast_res = model_fit.get_forecast(steps=len(df_test))
forecast_log = forecast_res.predicted_mean
forecast_var = forecast_res.var_pred_mean

df_test_real = np.exp(df_test)
forecast = np.exp(forecast_log)  # median forecast
forecast_mean = np.exp(forecast_log + 0.5 * forecast_var)

df_test_real.plot(label="Actual", color="blue")
forecast.index = df_test_real.index
forecast.plot(label="Forecast", color="red")
plt.legend()
plt.show()
