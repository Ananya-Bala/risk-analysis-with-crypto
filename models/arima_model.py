from statsmodels.tsa.arima.model import ARIMA

def fit_arima(series, order=(1, 0, 1)):
    """
    Fit ARIMA model on stationary series.
    """
    model = ARIMA(series, order=order)
    return model.fit()


def forecast_arima(model, steps):
    """
    Forecast future values using fitted ARIMA model.
    """
    forecast_obj = model.get_forecast(steps=steps)
    return forecast_obj.predicted_mean, forecast_obj.conf_int()


def compare_arima_models(series, p_values, q_values):
    """
    Compare multiple ARIMA models using AIC.
    """
    results = []

    for p in p_values:
        for q in q_values:
            try:
                model = ARIMA(series, order=(p, 0, q)).fit()
                results.append({
                    "p": p,
                    "q": q,
                    "AIC": model.aic
                })
            except:
                continue

    return sorted(results, key=lambda x: x["AIC"])