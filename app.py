import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# User input
ticker = input("Enter Stock Ticker: ")

# Fetch stock data
stock = yf.Ticker(ticker)
data = stock.history(period="1mo")

# Keep closing prices
data = data[['Close']]

# Create day numbers
data['Days'] = np.arange(len(data))

# X and Y
X = data[['Days']]
y = data['Close']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next day
next_day = [[len(data)]]
predicted_price = model.predict(next_day)

# Print prediction
print("Predicted Next Day Price:", predicted_price[0])
# Current price
current_price = y.iloc[-1]

print("Current Price:", current_price)

# Buy/Sell logic
if predicted_price[0] > current_price:
    print("Recommendation: BUY")
else:
    print("Recommendation: SELL")

# Graph size
plt.figure(figsize=(12,6))

# Line graph
plt.plot(data['Days'], y)

# Prediction point
plt.scatter(len(data), predicted_price[0], color='red', s=100)

# Prediction text
plt.text(
    len(data),
    predicted_price[0],
    f"${predicted_price[0]:.2f}",
    fontsize=10
)

# Labels
plt.title(f"{ticker} Stock Prediction")
plt.xlabel("Days")
plt.ylabel("Price")

plt.show()