import math
import pandas as pd
import numpy as np
from sklearn import preprocessing, svm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib import style
import datetime
import pickle

df = pd.read_excel('GOOGL.xlsx', engine='openpyxl')
df = df[['Open', 'High', 'Low', 'Adj Close', 'Volume']]

df = pd.read_excel('GOOGL.xlsx', engine='openpyxl', index_col='Date')
df.index = pd.to_datetime(df.index)

df['HL_PCT'] = (df['High'] - df['Adj Close']) / df['Adj Close'] * 100
df['PCT_Change'] = (df['Adj Close'] - df['Open']) / df['Adj Close'] * 100

forecast_col = 'Adj Close'
df.fillna(-99999, inplace=True)

forecast_out = int(math.ceil(0.1 * len(df) - 79))

df['label'] = df[forecast_col].shift(-forecast_out)

X = np.array(df.drop(['label'], axis=1))
X = preprocessing.scale(X)
X = X[:-forecast_out]
X_lately = X[-forecast_out:]

df.dropna( inplace=True)
y = np.array(df['label'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = LinearRegression()
clf.fit(X_train, y_train)
with open('LinearRegression.pickle', 'wb') as f:
    pickle.dump(clf, f)
pickle_in = open('LinearRegression.pickle', 'rb')
clf = pickle.load(pickle_in)

accuracy = clf.score(X_test, y_test)
forecast_set = clf.predict(X_lately)
print(forecast_set, accuracy, forecast_out)
df['Forecast'] = np.nan

last_date = df.iloc[-1].name
last_unix = last_date.timestamp()
one_day = 86400
next_unix = last_unix + one_day

for i in forecast_set:
    next_date = datetime.datetime.fromtimestamp(next_unix)
    next_unix += one_day
    df.loc[next_date] = [np.nan for _ in range(len(df.columns)-1)] + [i]

df['Adj Close'].plot()
df['Forecast'].plot()
plt.legend(loc=4)
plt.xlabel('Date')
plt.ylabel('Price')
plt.show()