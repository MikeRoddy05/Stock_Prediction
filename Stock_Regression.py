import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import datetime

from sklearn.preprocessing import MinMaxScaler

from keras.models import Sequential, Model
from keras.layers import Dense, LSTM, Dropout, Input

stock = "AAPL"
epoch_total = 50
future_days = 7
window = 60

today = datetime.date.today()

print(today)

## LOAD DATA ##

data = yf.download(stock, start="2014-01-01", end=today)

data['MA10'] = data['Close'].rolling(10).mean()
data['MA50'] = data['Close'].rolling(50).mean()

data['Return'] = data['Close'].pct_change()

data = data.dropna()

features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA10', 'MA50', 'Return']
n_features = len(features)


train_data = data[data.index < "2024-01-01"]
test_data = data[data.index >= "2024-01-01"]

dataset = train_data[features].values

## NORMALIZE DATA ##

scalar = MinMaxScaler(feature_range=(0,1))
scaled_data = scalar.fit_transform(dataset)

## TRAINING ##

X_train = []
Y_train = []

for i in range (window, len(scaled_data)-1):
    X_train.append(scaled_data[i-window:i])
    Y_train.append(scaled_data[i,3])
    
X_train, Y_train = np.array(X_train), np.array(Y_train)

print("X_train shape:", X_train.shape, "Y_train shape:", Y_train.shape)


## BUILD REGRESSION AND RNN MODEL ##

inp = Input(shape=(X_train.shape[1], X_train.shape[2]))
x = LSTM(100, return_sequences=True)(inp)
x = Dropout(0.2)(x)

x = LSTM(100, return_sequences=False)(x)
x = Dropout(0.2)(x)

output = Dense(1)(x)

model = Model(inp, output)

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()


## TRAIN AND TEST ##
from keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)

model.fit(X_train, Y_train, epochs=epoch_total, batch_size=32, callbacks=[early_stop])


# Combine last 60 days of training with test
combined = pd.concat([train_data[features].iloc[-window:], test_data[features]])
scaled_combined = scalar.transform(combined.values)

X_test = []

for i in range(window, len(scaled_combined)):
    X_test.append(scaled_combined[i-window:i])

X_test = np.array(X_test)

predicted_scaled = model.predict(X_test)

dummy = np.zeros((len(predicted_scaled), n_features))
dummy[:, 3] = predicted_scaled[:, 0]
predicted_prices = scalar.inverse_transform(dummy)[:, 3]

## PLOT ##

prices = test_data['Close'].values
plt.plot(prices, color='black', label='Actual Price')
plt.plot(predicted_prices, color='green', label='Predicted Price')
plt.title('Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()


new_data = test_data.copy()
new_scaled = scalar.transform(new_data[features].values)



# Prepare sequences (same 60-day window)
X_new = []
Y_new = []

for i in range(window, len(new_scaled)):
    X_new.append(new_scaled[i-window:i])
    Y_new.append(new_scaled[i, 3])

X_new, Y_new = np.array(X_new), np.array(Y_new)

# Fine-tune the existing model
model.fit(X_new, Y_new, epochs=10, batch_size=32)  # small epochs to adjust weights

## REAL WORLD EXAMPLE: WHAT IS TOMORROW'S PRICE ##

start = today - datetime.timedelta(days=7)
closings_week = yf.download(f'{stock}', start=start, end=today)
last_close = float(closings_week['Close'].iloc[-1].item())

print(f"{stock}'s last Closing price: ${last_close:.2f}")

full_scaled = scalar.transform(data[features].values)
future_inputs = full_scaled[-window:].copy()   # shape: (60, 8)
 
print(f"\nPredicted prices for next {future_days} days:")
for i in range(future_days):
    seq = future_inputs[-window:].reshape(1, window, n_features)
    pred = model.predict(seq, verbose=0) 
 
    new_day = future_inputs[-1].copy()
    new_day[3] = pred[0, 0]
 
    dummy_row = np.zeros((1, n_features))
    dummy_row[0, 3] = pred[0, 0]
    pred_price = scalar.inverse_transform(dummy_row)[0, 3]
 
    print(f"  Day {i + 1}: ${pred_price:.2f}")
 
    future_inputs = np.vstack([future_inputs, new_day])


