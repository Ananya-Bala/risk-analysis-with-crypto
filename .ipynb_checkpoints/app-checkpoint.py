import streamlit as st
from data_loader import fetch_crypto_data
from risk_metrics import annualized_volatility, sharpe_ratio, max_drawdown
from forecasting import render

st.set_page_config(page_title="Crypto Dashboard", layout="wide")

def dashboard():

    st.sidebar.title("📊 Dashboard")

    asset = st.sidebar.selectbox(
        "Select Asset",
        ["BTC-USD", "ETH-USD"]
    )

    page = st.sidebar.radio(
        "Go to",
        [
            "EDA",
            "Volatility Analysis",
            "Forecasting",
            "Insights",
            "Sentiment Analysis"
        ]
    )

    if page == "EDA":
        df = fetch_crypto_data(asset)
        st.title(f"EDA - {asset}")
        st.line_chart(df.set_index("Date")["Close"])

    elif page == "Volatility Analysis":
        df = fetch_crypto_data(asset)
        vol = annualized_volatility(df["Log_Return"])
        sharpe = sharpe_ratio(df["Log_Return"])
        dd = max_drawdown(df["Close"].values)

        col1, col2, col3 = st.columns(3)
        col1.metric("Annual Volatility", f"{vol:.3f}")
        col2.metric("Sharpe Ratio", f"{sharpe:.3f}")
        col3.metric("Max Drawdown", f"{dd:.3f}")

    elif page == "Forecasting":
        render(asset)

    elif page == "Insights":
        st.write("Coming soon")

    elif page == "Sentiment Analysis":
        st.write("Coming soon")

dashboard()