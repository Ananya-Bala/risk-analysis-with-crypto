from statsmodels.tsa.arima.model import ARIMA

def fit_arimax(series, exog, order=(1, 0, 1)):
    """
    Fit ARIMAX model with exogenous variables.
    """
    model = ARIMA(series, exog=exog, order=order)
    return model.fit()


def forecast_arimax(model, exog_future, steps):
    """
    Forecast using ARIMAX model.
    """
    forecast = model.get_forecast(steps=steps, exog=exog_future)
    return forecast.predicted_mean, forecast.conf_int()