"""Trains and compares models, saves the best one + metrics."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = ["area_sqft", "bedrooms", "bathrooms", "age_years", "floor", "distance_km", "parking", "lift"]
CAT = ["city", "locality", "property_type", "furnishing"]
FEATURES = NUM + CAT
TARGET = "price_lakh"


def build(model):
    pre = ColumnTransformer([("num", "passthrough", NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("model", model)])


def main():
    df = pd.read_csv("data/all_properties.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=4,
                                                       learning_rate=0.08, random_state=42),
    }
    results, best_name, best_pipe, best_r2 = {}, None, None, -1
    for name, mdl in candidates.items():
        pipe = build(mdl).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2, mae = r2_score(y_test, pred), mean_absolute_error(y_test, pred)
        results[name] = {"r2": round(r2, 4), "mae_lakh": round(mae, 2)}
        print(f"{name:20s} R2={r2:.4f}  MAE={mae:.2f} lakh")
        if r2 > best_r2:
            best_name, best_pipe, best_r2 = name, pipe, r2

    # Feature importance grouped by original column
    names = best_pipe.named_steps["pre"].get_feature_names_out()
    imp = getattr(best_pipe.named_steps["model"], "feature_importances_", None)
    grouped = {}
    if imp is not None:
        for n, v in zip(names, imp):
            n = n.split("__", 1)[1]
            col = next(c for c in FEATURES if n == c or n.startswith(c + "_"))
            grouped[col] = grouped.get(col, 0) + float(v)
        grouped = dict(sorted(grouped.items(), key=lambda kv: -kv[1]))

    joblib.dump(best_pipe, "models/price_model.joblib")
    json.dump({"best_model": best_name, "results": results,
               "importance": {k: round(v, 4) for k, v in grouped.items()},
               "train_rows": len(X_train), "test_rows": len(X_test)},
              open("models/metrics.json", "w"), indent=2)
    print("Best model:", best_name)


if __name__ == "__main__":
    main()
