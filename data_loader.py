import yfinance as yf
import pandas as pd
import numpy as np


def fetch_crypto_data(ticker: str, start: str = "2020-01-01") -> pd.DataFrame:
    """
    Fetch historical crypto data from Yahoo Finance.
    
    Parameters:
        ticker (str): e.g., 'BTC-USD', 'ETH-USD'
        start (str): start date for data
        
    Returns:
        pd.DataFrame: cleaned dataframe with additional features
    """
    
    df = yf.download(ticker, start=start, progress=False)

    # FIX MultiIndex issue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:
        raise ValueError(f"No data fetched for {ticker}")

    # Keep only required columns
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

    # Reset index (Date becomes column)
    df.reset_index(inplace=True)

    # Log Returns (for volatility & ARIMA)
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Daily Returns %
    df['Daily_Return_%'] = df['Close'].pct_change() * 100

    # Rolling Volatility (30-day)
    df['Rolling_Volatility_30'] = df['Log_Return'].rolling(window=30).std()

    # Drop NaN rows created by calculations
    df.dropna(inplace=True)

    return df


def fetch_multiple_cryptos(tickers: list, start: str = "2020-01-01"):
    combined_df = None

    for ticker in tickers:
        df = fetch_crypto_data(ticker, start)

        # Rename columns with ticker prefix
        df = df.rename(columns={
            "Close": f"{ticker}_Close",
            "Log_Return": f"{ticker}_Log_Return",
            "Rolling_Volatility_30": f"{ticker}_Volatility"
        })

        # Keep only needed columns for comparison
        df = df[[
            "Date",
            f"{ticker}_Close",
            f"{ticker}_Log_Return",
            f"{ticker}_Volatility"
        ]]

        if combined_df is None:
            combined_df = df
        else:
            combined_df = combined_df.merge(df, on="Date", how="inner")

    return combined_df