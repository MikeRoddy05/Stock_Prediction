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

today = datetime.date.today()

print(today)


data = yf.download(f'{stock}', start="2014-01-01", end="2024-01-01")

dataset = data['Close'].values
dataset = dataset.reshape(-1, 1)

## NORMALIZE DATA ##

scalar = MinMaxScaler(feature_range=(0,1))
scaled_data = scalar.fit_transform(dataset)

## TRAINING ##

X_train = []
Y_train = []

for i in range (60, len(scaled_data)):
    X_train.append(scaled_data[i-60:i, 0])
    Y_train.append(scaled_data[i,0])
    
X_train, Y_train = np.array(X_train), np.array(Y_train)

print("Shape before reshape:", X_train.shape)

X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

## BUILD REGRESSION AND CNN MODEL ##

input = Input(shape=(X_train.shape[1], 1))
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

prices = test_data['Close'].values
dataset_total = pd.concat((data['Close'], test_data['Close']), axis=0)

inputs = dataset_total[len(dataset_total) - len(test_data) - 60:].values
inputs.reshape(-1, 1)
inputs = scalar.transform(inputs)


X_test = []

for i in range(60, len(inputs)):
    X_test.append(inputs[i-60:i, 0])

X_test = np.array(X_test)

X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

predicted_prices = model.predict(X_test)

# inverse scaling
predicted_prices = scalar.inverse_transform(predicted_prices)


plt.plot(prices, color='black', label='Actual Price')
plt.plot(predicted_prices, color='green', label='Predicted Price')
plt.title('Stock Price Prediction')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
plt.show()


# Download new data (2024-2025)
new_data = yf.download(f'{stock}', start="2024-01-01", end="2025-01-01")
new_dataset = new_data['Close'].values.reshape(-1, 1)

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

real_data = scaled_data[-60:]
real_data = real_data.reshape(1, real_data.shape[0], 1)
next_day_price = model.predict(real_data)
next_day_price = scalar.inverse_transform(next_day_price)

start = today - datetime.timedelta(days=7)
closings_week = yf.download(f'{stock}', start=start, end=today)
last_close = float(closings_week['Close'].iloc[-1].item())

print(f"{stock}'s Closing price for 4-6-2026: {last_close:.2f}")
print(f"{stock}'s prediced closing price for 04-07-2026: {next_day_price[0,0]:.2f}")
print(f"{stock}'s prediced closing price for 04-08-2026")

