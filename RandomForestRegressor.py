import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv('fake_bank_statement.csv')
df = df[df['Amount'] < 0]
df['Amount'] = df['Amount'].abs()

lags = 8
for i in range(1, lags+1):
    df[f'Lag{i}'] = df['Amount'].shift(i)

df = df.dropna()

X = df[[f'Lag{i}' for i in range(1, lags+1)]]
y = df['Amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

preds = rf.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, preds))
print("Random Forest RMSE:", rmse)
