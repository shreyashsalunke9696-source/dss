# =====================================
# CLEAN UI DSS (STREAMLIT + ML)
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Stock DSS", layout="wide")

st.title("📦 Stock Management DSS")

# -------------------------------
# SIDEBAR (Filters)
# -------------------------------
st.sidebar.header("🔍 Filters")

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file, nrows=5000)

    # Cleaning
    df['Order_Demand'] = df['Order_Demand'].astype(str)
    df['Order_Demand'] = df['Order_Demand'].str.replace("(", "-", regex=False)
    df['Order_Demand'] = df['Order_Demand'].str.replace(")", "", regex=False)
    df['Order_Demand'] = pd.to_numeric(df['Order_Demand'], errors='coerce')

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna()
    df = df.sort_values(by='Date')

    # -------------------------------
    # FILTERS (BASED ON YOUR DATASET)
    # -------------------------------
    warehouse = st.sidebar.selectbox("Warehouse", df['Warehouse'].unique())
    category = st.sidebar.selectbox("Category", df['Product_Category'].unique())

    filtered = df[(df['Warehouse'] == warehouse) & 
                  (df['Product_Category'] == category)]

    product = st.sidebar.selectbox("Product", filtered['Product_Code'].unique())

    data = filtered[filtered['Product_Code'] == product]

    # -------------------------------
    # AGGREGATION
    # -------------------------------
    daily_data = data.groupby('Date')['Order_Demand'].sum().reset_index()

    # -------------------------------
    # ML MODEL
    # -------------------------------
    daily_data['Day'] = np.arange(len(daily_data))

    X = daily_data[['Day']]
    y = daily_data['Order_Demand']

    model = LinearRegression()
    model.fit(X, y)

    daily_data['Forecast'] = model.predict(X)

    # -------------------------------
    # DSS LOGIC
    # -------------------------------
    st.sidebar.subheader("⚙️ Settings")
    lead_time = st.sidebar.slider("Lead Time", 1, 15, 5)
    current_stock = st.sidebar.number_input("Current Stock", value=500)

    daily_data['Reorder_Point'] = daily_data['Forecast'] * lead_time

    latest = daily_data.iloc[-1]

    # -------------------------------
    # KPI CARDS
    # -------------------------------
    col1, col2, col3 = st.columns(3)

    col1.metric("📦 Current Stock", int(current_stock))
    col2.metric("📈 Forecast Demand", int(latest['Forecast']))
    col3.metric("⚠️ Reorder Point", int(latest['Reorder_Point']))

    # -------------------------------
    # DECISION BOX
    # -------------------------------
    st.subheader("📢 Decision")

    if current_stock < latest['Reorder_Point']:
        st.error("⚠️ Reorder Required Immediately!")
    else:
        st.success("✅ Stock Level is Safe")

    # -------------------------------
    # GRAPH 1: ACTUAL DEMAND
    # -------------------------------
    st.subheader("📊 Demand Trend")

    fig1, ax1 = plt.subplots()
    ax1.plot(daily_data['Date'], daily_data['Order_Demand'])
    ax1.set_title("Actual Demand")
    st.pyplot(fig1)

    # -------------------------------
    # GRAPH 2: ML FORECAST
    # -------------------------------
    st.subheader("🤖 ML Forecast")

    fig2, ax2 = plt.subplots()
    ax2.plot(daily_data['Date'], daily_data['Order_Demand'], label="Actual")
    ax2.plot(daily_data['Date'], daily_data['Forecast'], label="Forecast")
    ax2.legend()
    st.pyplot(fig2)

    # -------------------------------
    # DATA TABLE
    # -------------------------------
    st.subheader("📄 Recent Data")

    st.dataframe(daily_data.tail(10))

else:
    st.info("⬅️ Upload your dataset from sidebar")
