import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import pickle
import math
from sklearn import preprocessing
import numpy as np

df = pd.read_csv('fake_bank_statement.csv')
df = df[df['Amount'] < 0]
df['Amount'] = df['Amount'].abs()

df['Date'] = pd.to_datetime(df['Date'], format='mixed')

forecast_col = 'Amount'
forecast_out = int(math.ceil(len(df) * 0.5))

df['label'] = df[forecast_col].shift(-forecast_out)

X = np.array(df.drop(['label'], axis=1))
X = preprocessing.scale(X)
X = X[:-forecast_out]
X_lately = X[-forecast_out:]

lag_cols = []
lags=8
for i in range(1, lags+1):
    df[f'Lag{i}'] = df['Amount'].shift(i)
    lag_cols.append(f'Lag{i}')

df.dropna()
X = df[lag_cols]
y = df['Amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

clf = LinearRegression()
clf.fit(X_train, y_train)
with open('CSNEAregressor.pickle', 'wb') as f:
    pickle.dump(clf, f)
pickle_in = open('CSNEAregressor.pickle', 'rb')
clf = pickle.load(pickle_in)

accuracy = clf.score(X_test, y_test)
forecast_set = clf.predict(X_lately)
print(forecast_set, accuracy, forecast_out)




