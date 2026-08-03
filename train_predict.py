from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("train-test.csv")
VALIDATION_PATH = Path("validation.csv")
TEMPLATE_PATH = Path("validation-predictions-template.csv")
DECEMBER_PATH = Path("december-chart-inputs.csv")
PREDICTIONS_PATH = Path("validation_predictions.csv")
METRICS_PATH = Path("model_validation_metrics.csv")

TARGET = "posted_rate"
ID_COLUMN = "load_id"
DATE_COLUMN = "date"
CATEGORICAL_COLUMNS = ["pickup", "delivery", "equipment", "route", "lane_equipment"]


def rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def city_coordinates(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pickup = train[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery = train[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    cities = pd.concat([pickup, delivery], ignore_index=True)
    medians = cities.groupby("city")[["lat", "lon"]].median()
    return {city: (float(row.lat), float(row.lon)) for city, row in medians.iterrows()}


def fill_missing_coordinate_columns(frame: pd.DataFrame, coordinates: dict[str, tuple[float, float]]) -> pd.DataFrame:
    result = frame.copy()
    for city_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        if lat_col not in result.columns:
            result[lat_col] = result[city_col].map(lambda city: coordinates.get(city, (np.nan, np.nan))[0])
        if lon_col not in result.columns:
            result[lon_col] = result[city_col].map(lambda city: coordinates.get(city, (np.nan, np.nan))[1])
    return result


def add_features(frame: pd.DataFrame, coordinates: dict[str, tuple[float, float]]) -> pd.DataFrame:
    result = fill_missing_coordinate_columns(frame, coordinates)
    result = result.copy()

    for column in ["distance", "weight", "market_index", "quote_signal"]:
        if column not in result.columns:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result[DATE_COLUMN] = pd.to_datetime(result[DATE_COLUMN], errors="coerce")
    result["weight_clean"] = result["weight"].abs()
    result.loc[result["weight_clean"].eq(0), "weight_clean"] = np.nan
    result["month"] = result[DATE_COLUMN].dt.month
    result["dayofyear"] = result[DATE_COLUMN].dt.dayofyear
    result["dayofweek"] = result[DATE_COLUMN].dt.dayofweek
    result["route"] = result["pickup"].astype(str) + "->" + result["delivery"].astype(str)
    result["lane_equipment"] = result["route"] + "|" + result["equipment"].astype(str)
    result["lat_delta"] = result["delivery_lat"] - result["pickup_lat"]
    result["lon_delta"] = result["delivery_lon"] - result["pickup_lon"]
    result["abs_lat_delta"] = result["lat_delta"].abs()
    result["abs_lon_delta"] = result["lon_delta"].abs()
    result["distance_log"] = np.log1p(result["distance"])
    result["weight_log"] = np.log1p(result["weight_clean"])
    result["distance_x_market"] = result["distance"] * result["market_index"]
    result["distance_x_quote"] = result["distance"] * result["quote_signal"]
    result["market_x_quote"] = result["market_index"] * result["quote_signal"]
    return result


def feature_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    excluded = {TARGET, ID_COLUMN, DATE_COLUMN, "weight", "predicted_rate"}
    features = [column for column in frame.columns if column not in excluded]
    numeric = [column for column in features if column not in CATEGORICAL_COLUMNS]
    return features, numeric


def build_model(numeric_columns: list[str]) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=10),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    regressor = TransformedTargetRegressor(
        regressor=Ridge(alpha=75.0),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline(steps=[("preprocess", preprocessing), ("model", regressor)])


def predict_positive(model: Pipeline, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.maximum(model.predict(frame[features]), 1.0)


def write_validation_predictions(predictions: pd.DataFrame, values: np.ndarray) -> None:
    template = pd.read_csv(TEMPLATE_PATH)
    output = template[[ID_COLUMN]].merge(
        predictions[[ID_COLUMN]].assign(predicted_rate=values),
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    if output["predicted_rate"].isna().any():
        missing = int(output["predicted_rate"].isna().sum())
        raise ValueError(f"template merge left {missing} missing predictions")
    output["predicted_rate"] = output["predicted_rate"].round(2)
    output.to_csv(PREDICTIONS_PATH, index=False)


def write_december_predictions(december_features: pd.DataFrame, values: np.ndarray) -> None:
    december = pd.read_csv(DECEMBER_PATH)
    december["predicted_rate"] = np.maximum(values, 1.0).round(2)
    december.to_csv(DECEMBER_PATH, index=False)


def main() -> None:
    train_raw = pd.read_csv(TRAIN_PATH)
    validation_raw = pd.read_csv(VALIDATION_PATH)
    december_raw = pd.read_csv(DECEMBER_PATH)
    coordinates = city_coordinates(train_raw)

    train = add_features(train_raw, coordinates)
    validation = add_features(validation_raw, coordinates)
    december = add_features(december_raw, coordinates)
    features, numeric = feature_columns(train)

    holdout_train = train[train[DATE_COLUMN] < "2025-10-01"]
    holdout_valid = train[train[DATE_COLUMN] >= "2025-10-01"]
    holdout_model = build_model(numeric)
    holdout_model.fit(holdout_train[features], holdout_train[TARGET])
    holdout_pred = predict_positive(holdout_model, holdout_valid, features)

    metrics = pd.DataFrame(
        [
            {
                "split": "train_2025-01-01_to_2025-09-30__validate_2025-10-01_to_2025-10-31",
                "train_rows": len(holdout_train),
                "validation_rows": len(holdout_valid),
                "mae": mean_absolute_error(holdout_valid[TARGET], holdout_pred),
                "rmse": rmse(holdout_valid[TARGET], holdout_pred),
                "r2": r2_score(holdout_valid[TARGET], holdout_pred),
            }
        ]
    )
    metrics.to_csv(METRICS_PATH, index=False)

    final_model = build_model(numeric)
    final_model.fit(train[features], train[TARGET])
    validation_pred = predict_positive(final_model, validation, features)
    december_pred = predict_positive(final_model, december, features)

    write_validation_predictions(validation, validation_pred)
    write_december_predictions(december, december_pred)

    print(metrics.round(4).to_string(index=False))
    print(f"Wrote {PREDICTIONS_PATH} with {len(validation):,} predictions.")
    print(f"Updated {DECEMBER_PATH} with {len(december):,} fixed-lane predictions.")


if __name__ == "__main__":
    main()
