import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

# -------------------------------
# HEADER
# -------------------------------
st.markdown("<h1 style='text-align:center;'>💼 Smart Expense Tracker</h1>", unsafe_allow_html=True)
st.markdown("### AI-powered financial insights dashboard")

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/expenses.csv")

df = load_data()
df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.to_period('M').astype(str)

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("🔍 Filters")

category = st.sidebar.multiselect("Category", df['Category'].unique(), default=df['Category'].unique())
payment = st.sidebar.multiselect("Payment", df['Payment_Method'].unique(), default=df['Payment_Method'].unique())

df = df[(df['Category'].isin(category)) & (df['Payment_Method'].isin(payment))]

# -------------------------------
# KPI CARDS
# -------------------------------
total = df['Amount'].sum()
avg = df['Amount'].mean()
max_val = df['Amount'].max()

c1, c2, c3 = st.columns(3)

c1.markdown(f"### 💰 Total\n₹{total}")
c2.markdown(f"### 📊 Avg\n₹{round(avg,2)}")
c3.markdown(f"### 🔝 Max\n₹{max_val}")

# -------------------------------
# TABS
# -------------------------------
tab1, tab2, tab3 = st.tabs(["📊 Analysis", "📈 Trends", "🤖 Prediction"])

# -------------------------------
# TAB 1
# -------------------------------
with tab1:
    cat = df.groupby('Category')['Amount'].sum()
    fig, ax = plt.subplots()
    cat.plot(kind='bar', ax=ax)
    plt.title("Category Spending")
    plt.xticks(rotation=45)
    fig.savefig("images/ui_category.png")
    st.pyplot(fig)

# -------------------------------
# TAB 2
# -------------------------------
with tab2:
    month = df.groupby('Month')['Amount'].sum()
    fig, ax = plt.subplots()
    month.plot(marker='o', ax=ax)
    plt.title("Monthly Trend")
    fig.savefig("images/ui_trend.png")
    st.pyplot(fig)

# -------------------------------
# TAB 3 (ML - FIXED)
# -------------------------------
with tab3:
    st.subheader("🤖 Expense Prediction")

    from sklearn.linear_model import LinearRegression

    # Ensure enough data
    if len(df) < 10:
        st.warning("Not enough data for prediction.")
    else:
        # Aggregate monthly data
        monthly = df.groupby('Month')['Amount'].sum().reset_index()

        # Sort properly (IMPORTANT)
        monthly = monthly.sort_values('Month')

        # Create numeric index
        monthly['Index'] = range(len(monthly))

        X = monthly[['Index']].values
        y = monthly['Amount'].values

        # Train model
        model = LinearRegression()
        model.fit(X, y)

        # Predict next 3 months
        future_index = np.arange(len(monthly), len(monthly) + 3).reshape(-1, 1)
        predictions = model.predict(future_index)

        # Plot
        fig, ax = plt.subplots()

        ax.plot(monthly['Index'], y, marker='o', label="Actual")
        ax.plot(future_index, predictions, linestyle='--', marker='o', label="Predicted")

        ax.set_title("Future Expense Prediction")
        ax.legend()

        # Save image
        fig.savefig("images/ui_prediction.png")

        st.pyplot(fig)

        # Show prediction values
        st.write("### 📊 Predicted Expenses (Next 3 Months)")
        
        pred_df = pd.DataFrame({
            "Future_Month_Index": future_index.flatten(),
            "Predicted_Expense": predictions.astype(int)
        })

        st.dataframe(pred_df)

        # Insight
        if predictions[-1] > y.mean():
            st.warning("⚠ Future spending trend is increasing.")
        else:
            st.success("✅ Spending trend is stable or decreasing.")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Built using Data Science | Python | Streamlit")