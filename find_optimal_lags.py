import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

df = pd.read_csv('fake_bank_statement.csv')
df = df[df['Amount'] < 0]          
df['Amount'] = df['Amount'].abs()  
df = df[['Amount']]

def evaluate_lags(data, max_lags=15, test_size=0.2):
    results = []

    for n_lags in range(1, max_lags+1):
        df_lag = data.copy()
        
        for lag in range(1, n_lags+1):
            df_lag[f'Lag{lag}'] = df_lag['Amount'].shift(lag)
        
        df_lag = df_lag.dropna()
        if len(df_lag) < 2:  
            continue

        split_index = int(len(df_lag) * (1 - test_size))
        train = df_lag.iloc[:split_index]
        test = df_lag.iloc[split_index:]

        X_train = train.drop(columns=['Amount'])
        y_train = train['Amount']
        X_test = test.drop(columns=['Amount'])
        y_test = test['Amount']

        model = LinearRegression()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        results.append((n_lags, rmse))

    best_lag = min(results, key=lambda x: x[1])
    return results, best_lag

results, best = evaluate_lags(df, max_lags=15)
print("Lag vs Test RMSE:", results)
print("Best lag:", best)

'''OUTPUT:
Lag vs Test RMSE: [(1, np.float64(199.24252150644543)), (2, np.float64(199.15304078688874)), (3, np.float64(198.61033642064587)), (4, np.float64(200.31754528685818)), 
(5, np.float64(199.92644550748676)), (6, np.float64(199.6036321257548)), (7, np.float64(198.9892532454502)), (8, np.float64(198.13096270079268)), 
(9, np.float64(199.39763512820224)), (10, np.float64(198.27194643494067)), (11, np.float64(198.4942481789822)), (12, np.float64(199.44872568884935)), 
(13, np.float64(199.86260994046387)), (14, np.float64(204.08549410521832)), (15, np.float64(208.78214295655516))]

Best lag: (8, np.float64(198.13096270079268))
'''

