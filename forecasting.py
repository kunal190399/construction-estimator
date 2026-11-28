"""Fit historical rate and tree models, calibrate ranges, and score holdouts."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from data_pipeline import CATEGORICAL, FEATURES, NUMERIC, TRADES

BASELINE = "Historical rate"
MODELS = (BASELINE, "Random Forest", "Gradient Boosting")
TARGETS = {"labour_hours": "Labour hours", "material_qty": "Material quantity"}
NOMINAL_COVERAGE = 0.80


def predict(model, radius, frame):
    rate = model.predict(frame[FEATURES]) if hasattr(model, "predict") else model
    scope = frame["scope"].to_numpy()
    estimate = np.maximum(0, rate * scope)
    return estimate, np.maximum(0, estimate - radius * scope), estimate + radius * scope


def fit_and_evaluate(train, calibrate, test):
    fitted = {}
    scores = []
    predictions = []
    for trade in TRADES:
        train_trade = train.loc[train["trade"] == trade]
        calibration_trade = calibrate.loc[calibrate["trade"] == trade]
        test_trade = test.loc[test["trade"] == trade]
        for target in TARGETS:
            train_rates = train_trade[target] / train_trade["scope"]
            models = {
                BASELINE: train_trade[target].sum() / train_trade["scope"].sum(),
                "Random Forest": RandomForestRegressor(
                    n_estimators=150, min_samples_leaf=5, random_state=42,
                ),
                "Gradient Boosting": GradientBoostingRegressor(
                    n_estimators=120, max_depth=2, learning_rate=0.05, random_state=42,
                ),
            }
            for name, model in models.items():
                if name != BASELINE:
                    transform = ColumnTransformer([
                        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
                        ("numbers", "passthrough", NUMERIC),
                    ])
                    model = make_pipeline(transform, model)
                    model.fit(train_trade[FEATURES], train_rates)
                estimate, _, _ = predict(model, 0, calibration_trade)
                errors = np.abs(calibration_trade[target].to_numpy() - estimate)
                rate_errors = errors / calibration_trade["scope"].to_numpy()
                rank = min(len(rate_errors), int(np.ceil((len(rate_errors) + 1) * NOMINAL_COVERAGE)))
                radius = float(np.sort(rate_errors)[rank - 1])
                fitted[trade, target, name] = (model, radius)

                estimate, low, high = predict(model, radius, test_trade)
                actual = test_trade[target].to_numpy()
                absolute_error = np.abs(actual - estimate)
                denominator = np.abs(actual).sum()
                scores.append({
                    "trade": trade, "target": target, "Model": name,
                    "MAE": absolute_error.mean(),
                    "WAPE": absolute_error.sum() / denominator if denominator else np.nan,
                    "Range coverage": ((actual >= low) & (actual <= high)).mean(),
                })
                predictions.append(pd.DataFrame({
                    "trade": trade, "target": target, "Model": name,
                    "Work package": test_trade["package_id"].to_numpy(),
                    "Actual": actual, "Predicted": estimate, "Low": low, "High": high,
                }))
    return fitted, pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)
