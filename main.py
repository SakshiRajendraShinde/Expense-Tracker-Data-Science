import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# 1. CREATE SYNTHETIC DATA
# -------------------------------

np.random.seed(42)

dates = pd.date_range(start="2024-01-01", periods=200)

categories = ['Food', 'Travel', 'Rent', 'Shopping', 'Utilities', 'Entertainment']
payment_methods = ['Cash', 'Card', 'UPI']

data = {
    'Date': np.random.choice(dates, 200),
    'Category': np.random.choice(categories, 200),
    'Amount': np.random.randint(100, 5000, 200),
    'Payment_Method': np.random.choice(payment_methods, 200)
}

df = pd.DataFrame(data)

# Save dataset
df.to_csv('data/expenses.csv', index=False)

print("Dataset Created!")

# -------------------------------
# 2. DATA CLEANING
# -------------------------------

df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.to_period('M')

# -------------------------------
# 3. ANALYSIS
# -------------------------------

# Category-wise spending
category_spending = df.groupby('Category')['Amount'].sum().sort_values(ascending=False)

# Monthly spending
monthly_spending = df.groupby('Month')['Amount'].sum()

# -------------------------------
# 4. VISUALIZATION
# -------------------------------

plt.figure(figsize=(8,5))
category_spending.plot(kind='bar')
plt.title("Category-wise Spending")
plt.savefig("images/category_spending.png")
plt.show()

plt.figure(figsize=(8,5))
monthly_spending.plot()
plt.title("Monthly Spending Trend")
plt.savefig("images/monthly_trend.png")
plt.show()

plt.figure(figsize=(6,6))
category_spending.plot(kind='pie', autopct='%1.1f%%')
plt.title("Expense Distribution")
plt.savefig("images/pie_chart.png")
plt.show()

# -------------------------------
# 5. INSIGHTS
# -------------------------------

top_category = category_spending.idxmax()
print(f"Highest spending category: {top_category}")

if category_spending.max() > 20000:
    print("Warning: Overspending detected!")