import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from data_loader import fetch_multiple_cryptos
from models.arima_model import fit_arima, forecast_arima
from models.evaluation import evaluate_forecast
from models.diagnostics import plot_acf_series, plot_pacf_series


def render(asset):

    st.title(f"📈 Forecasting – {asset}")

    crypto_df = fetch_multiple_cryptos(["BTC-USD", "ETH-USD"])

    close_col = f"{asset}_Close"
    return_col = f"{asset}_Log_Return"

    tab1, tab2, tab3 = st.tabs(["Forecast", "Evaluation", "Diagnostics"])

    # =============================
    # 🔹 TAB 1: FORECAST
    # =============================
    with tab1:

        model = fit_arima(crypto_df[return_col], order=(1, 0, 1))
        forecast_returns, conf_int = forecast_arima(model, steps=30)

        last_price = crypto_df[close_col].iloc[-1]

        forecast_prices = []
        current_price = last_price

        for r in forecast_returns:
            current_price *= np.exp(r)
            forecast_prices.append(current_price)

        future_dates = pd.date_range(
            start=crypto_df["Date"].iloc[-1],
            periods=31,
            freq="D"
        )[1:]

        fig, ax = plt.subplots()

        ax.plot(
            crypto_df["Date"],
            crypto_df[close_col],
            label="Historical"
        )

        ax.plot(
            future_dates,
            forecast_prices,
            label="Forecast"
        )

        ax.legend()
        ax.set_title("30-Day Forecast")

        st.pyplot(fig)

    # =============================
    # 🔹 TAB 2: EVALUATION
    # =============================
    with tab2:

        # Simple 80-20 train-test split
        split_point = int(len(crypto_df[return_col]) * 0.8)
        train = crypto_df[return_col][:split_point]
        test = crypto_df[return_col][split_point:]

        model = fit_arima(train, order=(1, 0, 1))
        predictions = model.forecast(steps=len(test))

        result = evaluate_forecast(test, predictions)
        rmse = result["RMSE"]
        mae = result["MAE"]

        col1, col2 = st.columns(2)
        col1.metric("RMSE", f"{rmse:.6f}")
        col2.metric("MAE", f"{mae:.6f}")

    # =============================
    # 🔹 TAB 3: DIAGNOSTICS
    # =============================
    with tab3:

        st.subheader("ACF & PACF Plots")

        fig1 = plot_acf_series(crypto_df[return_col])
        st.pyplot(fig1)

        fig2 = plot_pacf_series(crypto_df[return_col])
        st.pyplot(fig2)