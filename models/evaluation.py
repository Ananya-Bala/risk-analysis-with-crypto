import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def calculate_rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


def calculate_mae(actual, predicted):
    return mean_absolute_error(actual, predicted)


def evaluate_forecast(actual, predicted):
    rmse = calculate_rmse(actual, predicted)
    mae = calculate_mae(actual, predicted)

    return {
        "RMSE": rmse,
        "MAE": mae
    }