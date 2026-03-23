import numpy as np

def annualized_volatility(log_returns, trading_days=365):
    return np.std(log_returns) * np.sqrt(trading_days)

def sharpe_ratio(log_returns, risk_free_rate=0.02, trading_days=365):
    excess_returns = np.mean(log_returns) * trading_days - risk_free_rate
    volatility = np.std(log_returns) * np.sqrt(trading_days)
    return excess_returns / volatility

def max_drawdown(prices):
    cumulative_max = np.maximum.accumulate(prices)
    drawdown = (prices - cumulative_max) / cumulative_max
    return np.min(drawdown)