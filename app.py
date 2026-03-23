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
        st.title(f"Volatility Analysis - {asset}")
        
        df = fetch_crypto_data(asset)

        vol = annualized_volatility(df['Log_Return'])
        sharpe = sharpe_ratio(df['Log_Return'])
        dd = max_drawdown(df['Close'].values)

        col1, col2, col3 = st.columns(3)
        col1.metric("Annual Volatility", f"{vol:.3f}")
        col2.metric("Sharpe Ratio", f"{sharpe:.3f}")
        col3.metric("Max Drawdown", f"{dd:.3f}")

    elif page == "Forecasting":
        render(asset)

    elif page == "Insights":
        import numpy as np

        st.title(f"📊 Research Insights – {asset}")

        df = fetch_crypto_data(asset)
        returns = df["Log_Return"]

        mean_return = np.mean(returns)
        volatility = np.std(returns)
        skewness = returns.skew()
        kurtosis = returns.kurt()

        st.markdown("## 1️⃣ Stationarity & Return Behavior")

        st.markdown(f"""
        - Mean of log returns ≈ **{mean_return:.6f}**
        - Standard deviation ≈ **{volatility:.6f}**
        - Log transformation converts non-stationary price series into weakly stationary returns.
        - Returns fluctuate around zero mean with relatively stable variance.
        """)

        st.markdown("## 2️⃣ Market Efficiency Observation")

        st.markdown("""
        - Rapid decay in autocorrelation suggests limited linear predictability.
        - Behavior aligns with weak-form Efficient Market Hypothesis.
        - Return process resembles near-random walk dynamics.
        """)

        st.markdown("## 3️⃣ Volatility Clustering")

        st.markdown("""
        - High-volatility periods cluster together.
        - Indicates conditional heteroskedasticity.
        - Suggests ARCH/GARCH models may better capture volatility structure.
        """)

        st.markdown("## 4️⃣ Distributional Characteristics")

        st.markdown(f"""
        - Skewness: **{skewness:.3f}**
        - Kurtosis: **{kurtosis:.3f}**
        - Presence of excess kurtosis indicates fat-tailed behavior.
        - Crypto returns deviate from normality assumption.
        """)

        st.markdown("## 5️⃣ Risk Interpretation")

        st.markdown("""
        - Deep drawdowns highlight regime shifts.
        - High volatility implies significant tail risk.
        - Risk-adjusted returns indicate efficiency per unit risk.
        """)

        st.markdown("## 6️⃣ Model Limitations")

        st.markdown("""
        - ARIMA captures linear mean dynamics only.
        - Does not model volatility clustering explicitly.
        - Structural breaks may violate constant-parameter assumptions.
        - Non-linear models may improve forecasting performance.
        """)

        st.markdown("---")
        st.markdown("### 📌 Conclusion")
        st.markdown("""
        Crypto time series exhibit weak stationarity in returns,
        volatility clustering, heavy-tailed distributions,
        and limited linear predictability.
        ARIMA provides an interpretable baseline,
        while advanced volatility and regime-switching models
        may further enhance modeling depth.
        """)

    elif page == "Sentiment Analysis":
        from sentiment_analysis import render as sentiment_render
        sentiment_render(asset)

dashboard()