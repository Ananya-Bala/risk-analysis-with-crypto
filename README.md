# Cryptocurrency Time Series Analysis Dashboard

A comprehensive Streamlit dashboard for analyzing cryptocurrency data with ARIMA modeling, risk metrics, and sentiment analysis.

## Features

- **Exploratory Data Analysis (EDA)**: Visualize price trends and patterns
- **Volatility Analysis**: Calculate annualized volatility, Sharpe ratio, and maximum drawdown
- **Forecasting**: ARIMA-based time series forecasting with model evaluation
- **Research Insights**: Statistical analysis and market behavior interpretation
- **Sentiment Analysis**: News sentiment correlation with price movements

## Project Structure

```
crypto ts/
├── app.py                 # Main Streamlit application
├── data_loader.py          # Data fetching from Yahoo Finance
├── risk_metrics.py         # Risk calculation functions
├── forecasting.py          # ARIMA forecasting interface
├── sentiment_analysis.py    # Sentiment analysis module
├── models/
│   ├── arima_model.py      # ARIMA modeling functions
│   ├── arimax_model.py     # ARIMAX modeling with exogenous variables
│   ├── evaluation.py        # Model evaluation metrics
│   └── diagnostics.py      # Time series diagnostics
└── README.md              # This file
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install streamlit pandas numpy yfinance statsmodels scikit-learn matplotlib nltk
   ```

3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Dependencies

- streamlit: Web application framework
- pandas: Data manipulation
- numpy: Numerical computations
- yfinance: Financial data fetching
- statsmodels: Time series modeling
- scikit-learn: Model evaluation
- matplotlib: Plotting
- nltk: Natural language processing

## Usage

1. Select cryptocurrency (BTC-USD, ETH-USD)
2. Navigate between different analysis pages
3. View insights, forecasts, and risk metrics

## Model Details

- **ARIMA(1,0,1)**: Baseline time series model
- **Risk Metrics**: Annualized volatility, Sharpe ratio, maximum drawdown
- **Evaluation**: RMSE and MAE for forecast accuracy
- **Sentiment**: VADER-based sentiment analysis with correlation analysis
