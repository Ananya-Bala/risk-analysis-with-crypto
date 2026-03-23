import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def plot_acf_series(series, lags=30):
    fig = plot_acf(series, lags=lags)
    return fig


def plot_pacf_series(series, lags=30):
    fig = plot_pacf(series, lags=lags)
    return fig


def plot_residuals(model):
    residuals = model.resid

    fig, ax = plt.subplots()
    ax.plot(residuals)
    ax.set_title("Residuals Over Time")

    return fig