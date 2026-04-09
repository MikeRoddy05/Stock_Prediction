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

data_full = yf.download(stock, start="2014-01-01", end=today)

# features = ['Close']

features = ['Open', 'High', 'Low', 'Close', 'Volume']

dataset = data[features].values
# dataset = dataset.reshape(-1, 1)

dataset_full = data_full[features].values
# dataset_full = dataset_full.reshape(-1, 1)

## NORMALIZE DATA ##

scalar = MinMaxScaler(feature_range=(0,1))
scaled_data = scalar.fit_transform(dataset)

scaled_full_data = scalar.transform(dataset_full)

## TRAINING ##

X_train = []
Y_train = []

for i in range (60, len(scaled_data)):
    X_train.append(scaled_data[i-60:i])
    Y_train.append(scaled_data[i,3])
    
X_train, Y_train = np.array(X_train), np.array(Y_train)

print("Shape before reshape:", X_train.shape)

X_train = np.array(X_train)



## BUILD REGRESSION AND RNN MODEL ##

input = Input(shape=(60, len(features)))
x = LSTM(50, return_sequences=True)(input)
x = Dropout(0.2)(x)

x = LSTM(50, return_sequences=False)(x)
x = Dropout(0.2)(x)

output = Dense(1)(x)

model = Model(input, output)

model.compile(optimizer='adam', loss='mean_squared_error')


## TRAIN AND TEST ##

model.fit(X_train, Y_train, epochs=epoch_total, batch_size=32)


test_data = yf.download(f'{stock}', start="2024-01-01", end="2025-01-01")

prices = test_data[features].values
dataset_total = pd.concat((data[features], test_data[features]), axis=0)

inputs = dataset_total[len(dataset_total) - len(test_data) - 60:].values
inputs = scalar.transform(inputs)


X_test = []

for i in range(60, len(inputs)):
    X_test.append(inputs[i-60:i])

X_test = np.array(X_test)

# X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

predicted_prices = model.predict(X_test)

# inverse scaling
predicted_prices = scalar.inverse_transform(predicted_prices)


## PLOT ##

plt.plot(prices, color='black', label='Actual Price')
plt.plot(predicted_prices, color='green', label='Predicted Price')
plt.title('Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()


# Download new data (2024-2025)
new_data = yf.download(f'{stock}', start="2024-01-01", end=today)
new_dataset = new_data[features].values.reshape(-1, 1)

# Scale using the same scaler
new_scaled = scalar.transform(new_dataset)

# Prepare sequences (same 60-day window)
X_new = []
Y_new = []

for i in range(60, len(new_scaled)):
    X_new.append(new_scaled[i-60:i, 0])
    Y_new.append(new_scaled[i, 0])

X_new, Y_new = np.array(X_new), np.array(Y_new)
X_new = X_new.reshape(X_new.shape[0], X_new.shape[1], 1)

# Fine-tune the existing model
model.fit(X_new, Y_new, epochs=10, batch_size=32)  # small epochs to adjust weights

## REAL WORLD EXAMPLE: WHAT IS TOMORROW'S PRICE ##

# real_data = new_scaled[-60:]
# real_data = real_data.reshape(1, real_data.shape[0], 1)
# next_day_price = model.predict(real_data)
# next_day_price = scalar.inverse_transform(next_day_price)

start = today - datetime.timedelta(days=7)
closings_week = yf.download(f'{stock}', start=start, end=today)
last_close = float(closings_week['Close'].iloc[-1].item())

print(f"{stock}'s last Closing price: ${last_close:.2f}")
# print(f"{stock}'s prediced closing price for 04-07-2026: {next_day_price[0,0]:.2f}")
# print(f"{stock}'s prediced closing price for 04-08-2026")

future_inputs = scaled_full_data[-60:].copy()

for i in range(future_days):
    pred = model.predict(future_inputs[-60:].reshape(1, 60, len(features)))

    new_day = future_inputs[-1].copy()
    new_day[3] = pred[0,0]
    pred_price = scalar.inverse_transform(np.concatenate([np.zeros((1,3)), pred, np.zeros((1,1))], axis=1))[0,3]
    print(f"Predicted price for day {i+1}: ${pred_price:.2f}")
    future_inputs = np.vstack(future_inputs, new_day)


