"""
Data cleaning + modelling code taken from the notebook
(group3_buenos_aires_real_estate.ipynb), tidied into reusable functions.

Nothing in here uses Streamlit, so you can also import it in a notebook to test.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns the notebook drops from every file
COLS_TO_DROP = [
    "lat-lon", "price", "currency", "price_aprox_local_currency",
    "surface_total_in_m2", "price_usd_per_m2", "floor", "rooms",
    "expenses", "properati_url", "place_with_parent_names",
]

CAT_FEATURES = ["neighborhood", "province", "property_type"]
NUM_FEATURES = ["surface_covered_in_m2", "lat", "lon"]
TARGET = "price_aprox_usd"


# --------------------------------------------------------------------------
# 1. Loading + cleaning
# --------------------------------------------------------------------------
def find_csvs(folder: str) -> list:
    """Find the Properati CSV files inside a folder."""
    return sorted(glob.glob(os.path.join(folder, "buenos-aires-real-estate-*.csv")))


def clean_one(df: pd.DataFrame) -> pd.DataFrame:
    """Same steps the notebook repeats for file1 ... file5."""
    df = df.copy()

    # place_with_parent_names looks like "|Argentina|Capital Federal|Palermo|"
    parts = df["place_with_parent_names"].str.split("|", expand=True).reindex(columns=range(4))
    df["province"] = parts[2]
    df["neighborhood"] = parts[3]

    # lat-lon looks like "-34.58,-58.42"
    latlon = df["lat-lon"].str.split(",", expand=True).reindex(columns=range(2))
    df["lat"] = pd.to_numeric(latlon[0], errors="coerce")
    df["lon"] = pd.to_numeric(latlon[1], errors="coerce")

    df = df.drop(columns=COLS_TO_DROP, errors="ignore")
    return df.dropna().reset_index(drop=True)


def combine_files(frames: list) -> tuple:
    """Clean every file and stack them. Returns (combined, raw_row_count)."""
    raw_rows = int(sum(len(f) for f in frames))
    combined = pd.concat([clean_one(f) for f in frames], ignore_index=True)
    return combined, raw_rows


def remove_outliers(combined: pd.DataFrame) -> tuple:
    """
    Outlier steps from the notebook:
      1. keep prices between the 5th and 95th percentile
      2. keep surface area between the 10th and 95th percentile
      3. drop rows with price per sqm >= 10,000 (except Puerto Madero)
    Returns (real_estate, funnel) where funnel is a list of (step, rows).
    """
    funnel = [("After dropping missing values", len(combined))]

    lo, hi = combined[TARGET].quantile([0.05, 0.95])
    within1 = combined[combined[TARGET].between(lo, hi)]
    funnel.append(("After price filter (5th-95th pct)", len(within1)))

    a_lo, a_hi = within1["surface_covered_in_m2"].quantile([0.10, 0.95])
    within2 = within1[within1["surface_covered_in_m2"].between(a_lo, a_hi)]
    funnel.append(("After surface filter (10th-95th pct)", len(within2)))

    real_estate = within2.assign(
        price_per_sqm=lambda x: x[TARGET] / x["surface_covered_in_m2"]
    )
    mask = (real_estate["price_per_sqm"] >= 10_000) & (real_estate["neighborhood"] != "Puerto Madero")
    real_estate = real_estate[~mask].drop(columns="price_per_m2", errors="ignore")
    real_estate = real_estate.reset_index(drop=True)
    funnel.append(("After price/sqm filter (< 10,000)", len(real_estate)))
    return real_estate, funnel


def build_dataset(frames: list) -> dict:
    """Run the whole cleaning pipeline."""
    combined, raw_rows = combine_files(frames)
    real_estate, funnel = remove_outliers(combined)
    funnel.insert(0, ("Raw rows in the CSV files", raw_rows))
    return {"combined": combined, "real_estate": real_estate, "funnel": funnel}


# --------------------------------------------------------------------------
# 2. Modelling
# --------------------------------------------------------------------------
def _scores(y_true, y_pred) -> dict:
    return {
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def _make_pipeline(regressor):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES)],
        remainder="passthrough",
    )
    return make_pipeline(pre, StandardScaler(), regressor)


def train_models(real_estate: pd.DataFrame) -> dict:
    """Baseline vs RidgeCV vs LassoCV, exactly as in the notebook."""
    # The notebook used str.contains("apartment", "house"): the 2nd argument is
    # really `case=`, so this keeps apartments only.
    df = real_estate[real_estate["property_type"].str.contains("apartment")]

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    baseline = DummyRegressor().fit(X_train, y_train)
    ridge = _make_pipeline(
        RidgeCV(alphas=[0.001, 0.01, 1, 10, 100, 1000, 1000000], cv=5)
    ).fit(X_train, y_train)
    lasso = _make_pipeline(
        LassoCV(alphas=[0.001, 0.01, 0.1, 1.0, 10, 100, 1000, 1000000], max_iter=50000)
    ).fit(X_train, y_train)

    models = {"Baseline": baseline, "RidgeCV": ridge, "LassoCV": lasso}
    rows = []
    for name, m in models.items():
        tr, te = _scores(y_train, m.predict(X_train)), _scores(y_test, m.predict(X_test))
        rows.append({
            "Model": name,
            "Train RMSE": tr["RMSE"], "Test RMSE": te["RMSE"],
            "Train MAE": tr["MAE"], "Test MAE": te["MAE"],
            "Train R2": tr["R2"], "Test R2": te["R2"],
        })
    metrics = pd.DataFrame(rows).set_index("Model")
    best_name = metrics["Test RMSE"].idxmin()

    # Lasso coefficients (feature names tidied up for display)
    pre = lasso.steps[0][1]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    coefs = pd.Series(lasso.steps[-1][1].coef_, index=names)

    return {
        "models": models, "metrics": metrics, "best_name": best_name,
        "coefs": coefs, "lasso_alpha": lasso.steps[-1][1].alpha_,
        "ridge_alpha": ridge.steps[-1][1].alpha_,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "n_rows": len(df),
    }


def predict_price(model, surface, neighborhood, province, property_type, lat, lon) -> float:
    row = pd.DataFrame([{
        "surface_covered_in_m2": surface, "lat": lat, "lon": lon,
        "neighborhood": neighborhood, "province": province, "property_type": property_type,
    }])
    return float(model.predict(row)[0])
