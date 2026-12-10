"""Shared data loading, feature engineering and preprocessing.

Both the training code (src/train.py, notebooks) and the Streamlit app import
this module, so a prediction in the app goes through exactly the same steps as
the training data did.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hour.csv"

TARGET = "cnt"
# casual + registered == cnt exactly, so they are leakage; instant is a row id.
LEAKY_OR_ID = ["casual", "registered", "instant"]

# UCI stores weather values normalised; these are the documented divisors.
TEMP_MAX_C = 41.0      # temp  = t / 41   (t in Celsius, range -8..+39 in the docs)
ATEMP_MAX_C = 50.0     # atemp = t / 50   (t in Celsius, range -16..+50)
HUM_MAX = 100.0        # hum   = %/100
WIND_MAX = 67.0        # windspeed = speed / 67

# Season codes as they actually occur in the data (checked against day.csv):
# 1 starts 21 Dec, 2 starts 21 Mar, 3 starts 21 Jun, 4 starts 23 Sep.
# The UCI readme labels code 1 "springer"; by date it is winter.
SEASON_NAMES = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER_NAMES = {1: "Clear / partly cloudy", 2: "Mist / cloudy",
                 3: "Light rain or snow", 4: "Heavy rain / snow / storm"}

# Columns the model sees, by role.
CAT_COLS = ["season", "mnth", "hr", "weekday", "weathersit", "wd_hr", "daypart"]
BIN_COLS = ["yr", "holiday", "workingday"]
NUM_COLS = ["temp", "atemp", "hum", "windspeed",
            "hr_sin", "hr_cos", "doy_sin", "doy_cos", "wind_zero"]
FEATURES = CAT_COLS + BIN_COLS + NUM_COLS
TREE_FEATURES = [c for c in FEATURES if c != "daypart"]


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["datetime"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    return df.sort_values("datetime").reset_index(drop=True)


def season_from_date(ts: pd.Timestamp) -> int:
    md = (ts.month, ts.day)
    if md >= (12, 21) or md < (3, 21):
        return 1
    if md < (6, 21):
        return 2
    if md < (9, 23):
        return 3
    return 4


def daypart(hr: int) -> str:
    if hr <= 5:
        return "night"
    if hr <= 9:
        return "morning_peak"
    if hr <= 15:
        return "midday"
    if hr <= 19:
        return "evening_peak"
    return "late_evening"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive model features. Uses only information known at prediction time
    (calendar + weather for that hour); never the target or its components."""
    out = df.copy()
    out["weathersit"] = out["weathersit"].clip(upper=3)  # code 4 occurs 3 times
    out["hr_sin"] = np.sin(2 * np.pi * out["hr"] / 24)
    out["hr_cos"] = np.cos(2 * np.pi * out["hr"] / 24)
    doy = pd.to_datetime(out["dteday"]).dt.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 366)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 366)
    # Hour x working-day: commuting peaks only exist on working days.
    out["wd_hr"] = out["workingday"] * 100 + out["hr"]
    out["daypart"] = out["hr"].map(daypart)
    # 12.5% of windspeed values are exactly 0 -> likely missing/calm sensor reading.
    out["wind_zero"] = (out["windspeed"] == 0).astype(int)
    return out


def make_xy(df: pd.DataFrame):
    feats = add_features(df)
    return feats[FEATURES], feats[TARGET]


# ---------------------------------------------------------------- preprocessors
def linear_preprocessor(interaction: bool = True) -> ColumnTransformer:
    """One-hot categoricals + scaled numerics, for linear-family models."""
    cats = CAT_COLS if interaction else [c for c in CAT_COLS if c != "wd_hr"]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("bin", "passthrough", BIN_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ], remainder="drop", verbose_feature_names_out=False)


def raw_numeric_preprocessor() -> ColumnTransformer:
    """Every column treated as a number (no encoding) - the naive baseline for linear models."""
    raw = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
           "weathersit", "temp", "atemp", "hum", "windspeed"]
    return ColumnTransformer([("num", StandardScaler(), raw)], remainder="drop",
                             verbose_feature_names_out=False)


def tree_preprocessor() -> ColumnTransformer:
    """Trees split on the integer codes directly, so no encoding or scaling is
    needed. daypart is dropped (it is just a coarser version of hr)."""
    return ColumnTransformer([("rest", "passthrough", TREE_FEATURES)],
                             remainder="drop", verbose_feature_names_out=False)


# ------------------------------------------------------------- app helpers
def build_input_row(date: pd.Timestamp, hour: int, temp_c: float, feels_c: float,
                    humidity_pct: float, wind_kmh: float, weathersit: int,
                    holiday: bool) -> pd.DataFrame:
    """Turn human-unit inputs into a one-row frame in the dataset's schema."""
    date = pd.Timestamp(date).normalize()
    weekday = (date.dayofweek + 1) % 7          # dataset: 0 = Sunday
    workingday = int((weekday not in (0, 6)) and not holiday)
    row = {
        "dteday": date, "hr": int(hour), "season": season_from_date(date),
        "yr": int(date.year >= 2012), "mnth": date.month, "holiday": int(holiday),
        "weekday": weekday, "workingday": workingday, "weathersit": int(weathersit),
        "temp": temp_c / TEMP_MAX_C, "atemp": feels_c / ATEMP_MAX_C,
        "hum": humidity_pct / HUM_MAX, "windspeed": wind_kmh / WIND_MAX,
    }
    return pd.DataFrame([row])


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extension experiment only: demand 1h / 24h / 168h earlier, aligned on a
    complete hourly index so missing hours do not shift the lags."""
    s = df.set_index("datetime")[TARGET]
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    lags = pd.DataFrame({f"lag_{k}": full.shift(k) for k in (1, 24, 168)})
    return df.join(lags, on="datetime")


# ------------------------------------------------------- clustering feature
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

WEATHER_COLS = ["temp", "atemp", "hum", "windspeed"]


class WeatherRegime(BaseEstimator, TransformerMixin):
    """Appends a K-Means weather-regime label (fitted on the training fold only).

    Used to test whether an unsupervised weather segmentation adds information
    beyond the raw weather variables."""

    def __init__(self, n_clusters: int = 4, random_state: int = 0):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.scaler_ = StandardScaler().fit(X[WEATHER_COLS])
        self.km_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state)
        self.km_.fit(self.scaler_.transform(X[WEATHER_COLS]))
        return self

    def transform(self, X):
        X = X.copy()
        X["weather_regime"] = self.km_.predict(self.scaler_.transform(X[WEATHER_COLS]))
        return X
