import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/expenses.csv")

df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.to_period('M')

monthly = df.groupby('Month')['Amount'].sum().reset_index()
monthly['Month'] = monthly['Month'].astype(str)

# Convert month to numeric index
monthly['Month_Index'] = np.arange(len(monthly))

X = monthly[['Month_Index']]
y = monthly['Amount']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next 3 months
future_index = np.arange(len(monthly), len(monthly)+3).reshape(-1,1)
predictions = model.predict(future_index)

# Plot
plt.figure()
plt.plot(monthly['Month_Index'], y, label="Actual")
plt.plot(future_index, predictions, label="Predicted", linestyle='--')
plt.legend()
plt.title("Expense Prediction")

plt.savefig("images/prediction.png")
plt.show()

print("Predictions:", predictions)