import pandas as pd              # Import pandas for data handling
import matplotlib.pyplot as plt  # Import matplotlib for plotting
import numpy as np               # Import NumPy for numerical operations
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # Tools for ACF and PACF plots
from statsmodels.tsa.stattools import adfuller    # ADF test for stationarity
from statsmodels.tsa.arima.model import ARIMA     # ARIMA model for forecasting

df = pd.read_csv('fake_bank_statement.csv')   # Load CSV file into dataframe
df = df[df['Amount'] < 0]                     # Keep only negative (outgoing) transactions
df['Amount'] = df['Amount'].abs()             # Convert amounts to absolute values
amounts = df['Amount']                        # Store Amount column for convenience

def predictions(df):                          # Define a function to plot before/after log transform
    df = df.copy()                            # Copy dataframe to avoid modifying original
    df['LogAmount'] = np.log(df['Amount'])    # Apply log transformation
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))  # Create two side-by-side plots
    df['Amount'].plot(ax=axes[0], title='Before Log')    # Plot raw amounts
    df['LogAmount'].plot(ax=axes[1], title='After Log')  # Plot log-transformed amounts
    plt.show()                                # Display plots

predictions(df)                               # Call the function to show plots

df['LogAmount'] = np.log(df['Amount'])        # Add log-transformed column again for modelling
logamounts = df['LogAmount']                  # Store log amounts in variable

X = int(len(logamounts) * 0.8)                # Calculate 80% train / 20% test split index
df_train = logamounts.iloc[:X]                # Training data (first 80%)
df_test = logamounts.iloc[X:]                 # Test data (remaining 20%)

adf_test = adfuller(df_train)                 # Run Augmented Dickey-Fuller test for stationarity
print(f'p-value: {adf_test[1]}')              # Print ADF p-value

df_train_diff = df_train.diff().dropna()      # Difference data (d=1) and drop NaNs
df_train_diff.plot()                          # Plot differenced series
plt.show()                                    # Show plot

fig, axes = plt.subplots(1, 2, figsize=(12,4))      # Set up 2-panel figure for ACF & PACF
plot_acf(df_train_diff, lags=40, ax=axes[0])        # Plot ACF up to 40 lags
axes[0].set_title("ACF of Train Data")              # Title for ACF plot

plot_pacf(df_train_diff, lags=40, ax=axes[1])       # Plot PACF up to 40 lags
axes[1].set_title("PACF of Train Data")             # Title for PACF plot

plt.show()                                          # Display ACF/PACF charts

model = ARIMA(df_train, order=(1, 1, 1))            # Build ARIMA(1,1,1) model on training data
model_fit = model.fit()                              # Fit the ARIMA model

forecast_res = model_fit.get_forecast(steps=len(df_test))   # Forecast the same length as test set
forecast_log = forecast_res.predicted_mean                  # Extract predicted mean (log scale)
forecast_var = forecast_res.var_pred_mean                   # Extract forecast variance

df_test_real = np.exp(df_test)                    # Convert test log values back to original scale
forecast = np.exp(forecast_log)                   # Median forecast on original scale
forecast_mean = np.exp(forecast_log + 0.5 * forecast_var)  # Mean forecast using log-normal adjustment

df_test_real.plot(label="Actual", color="blue")    # Plot actual values
forecast.index = df_test_real.index               # Align forecast index with test data index
forecast.plot(label="Forecast", color="red")      # Plot forecast curve
plt.legend()                                      # Show legend
plt.show()                                        # Display final plot
