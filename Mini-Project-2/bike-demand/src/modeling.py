"""Experiment definitions, chronological validation and evaluation helpers."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (BaggingRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor)
from sklearn.linear_model import BayesianRidge, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import (BIN_COLS, CAT_COLS, NUM_COLS, TREE_FEATURES, WEATHER_COLS,
                          WeatherRegime, linear_preprocessor, raw_numeric_preprocessor,
                          tree_preprocessor)

SEED = 42
DEV_END = pd.Timestamp("2012-09-30 23:00")      # model selection uses data up to here
TEST_START = pd.Timestamp("2012-10-01 00:00")   # Q4 2012 is the untouched test set
CV_MONTHS = pd.period_range("2012-04", "2012-09", freq="M")


# ------------------------------------------------------------------ splits
def chronological_split(df: pd.DataFrame):
    dev = df[df["datetime"] <= DEV_END].reset_index(drop=True)
    test = df[df["datetime"] >= TEST_START].reset_index(drop=True)
    return dev, test


def walk_forward_folds(dev: pd.DataFrame):
    """Expanding-window, one-month-ahead folds. Fold k trains on everything
    before month k and validates on month k (Apr..Sep 2012). Training data is
    always strictly earlier than validation data, so no future information is used."""
    folds = []
    month = dev["datetime"].dt.to_period("M")
    for m in CV_MONTHS:
        tr = np.where(month < m)[0]
        va = np.where(month == m)[0]
        folds.append((tr, va))
    return folds


# --------------------------------------------------------------- builders
def log_target(pipe):
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def poly_preprocessor():
    """One-hot calendar/categorical features + polynomial expansion of weather."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("bin", "passthrough", BIN_COLS),
        ("poly", Pipeline([("sc", StandardScaler()),
                           ("pf", PolynomialFeatures(include_bias=False))]), WEATHER_COLS),
        ("cyc", StandardScaler(), [c for c in NUM_COLS if c not in WEATHER_COLS]),
    ], verbose_feature_names_out=False)


def profile_baseline():
    """Predicts the training mean of each (working-day, hour) cell: one-hot
    wd_hr + OLS reproduces the group means exactly."""
    prep = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), ["wd_hr"])])
    return Pipeline([("prep", prep), ("model", LinearRegression())])


def regime_tree_pipeline(model):
    prep = ColumnTransformer([("rest", "passthrough", TREE_FEATURES + ["weather_regime"])],
                             verbose_feature_names_out=False)
    return Pipeline([("regime", WeatherRegime(4)), ("prep", prep), ("model", model)])


def P(prep, model):
    return Pipeline([("prep", prep), ("model", model)])


def experiments():
    """(id, family, description, estimator, param_grid). Grid keys refer to the
    inner pipeline; log-target models are prefixed automatically."""
    E = []

    def add(eid, family, desc, est, grid=None, log=False):
        if log:
            est = log_target(est)
            grid = {f"regressor__{k}": v for k, v in (grid or {}).items()}
        E.append(dict(id=eid, family=family, desc=desc, est=est, grid=grid or {}, log=log))

    # Baselines
    add("B0", "Baseline", "Global mean", DummyRegressor())
    add("B1", "Baseline", "Mean per (working day × hour) cell", profile_baseline())
    # Linear family: shows the value of encoding, log target and the interaction
    add("L1", "OLS", "OLS · raw integer codes · raw target", P(raw_numeric_preprocessor(), LinearRegression()))
    add("L2", "OLS", "OLS · raw integer codes · log target", P(raw_numeric_preprocessor(), LinearRegression()), log=True)
    add("L3", "Linear Regression", "One-hot categoricals, no hr×workingday · log target",
        P(linear_preprocessor(interaction=False), LinearRegression()), log=True)
    add("L4", "Linear Regression", "One-hot + hr×workingday interaction · log target",
        P(linear_preprocessor(), LinearRegression()), log=True)
    add("L5", "Polynomial Regression", "L4 + polynomial weather terms · log target",
        P(poly_preprocessor(), LinearRegression()), {"prep__poly__pf__degree": [2, 3]}, log=True)
    add("L6", "Ridge", "Ridge on polynomial features · log target",
        P(poly_preprocessor(), Ridge()), {"model__alpha": [0.1, 1, 10, 30, 100],
                                          "prep__poly__pf__degree": [2, 3]}, log=True)
    add("L7", "Lasso", "Lasso on polynomial features · log target",
        P(poly_preprocessor(), Lasso(max_iter=20000)),
        {"model__alpha": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "prep__poly__pf__degree": [2]}, log=True)
    add("L8", "Bayesian Ridge", "Bayesian Ridge on polynomial features · log target",
        P(poly_preprocessor(), BayesianRidge()), {"prep__poly__pf__degree": [2, 3]}, log=True)
    add("U1", "PCA + Linear", "PCA on one-hot/scaled features → Linear Regression · log target",
        Pipeline([("prep", linear_preprocessor()), ("pca", PCA(random_state=SEED)), ("model", LinearRegression())]),
        {"pca__n_components": [10, 25, 50, 80]}, log=True)
    # Trees
    add("T1", "Decision Tree", "Single regression tree · raw target",
        P(tree_preprocessor(), DecisionTreeRegressor(random_state=SEED)),
        {"model__max_depth": [8, 12, 16, None], "model__min_samples_leaf": [1, 5, 20]})
    add("T2", "Bagging", "Bagged trees (100) · raw target",
        P(tree_preprocessor(), BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=SEED, n_jobs=1)),
        {"model__max_samples": [0.5, 1.0]})
    add("T3", "Random Forest", "Random forest (300) · raw target",
        P(tree_preprocessor(), RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)),
        {"model__max_features": [0.33, 0.6, 1.0], "model__min_samples_leaf": [1, 3]})
    add("T4", "Random Forest", "Random forest (300) · log target",
        P(tree_preprocessor(), RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)),
        {"model__max_features": [0.33, 0.6, 1.0], "model__min_samples_leaf": [1, 3]}, log=True)
    add("G1", "Gradient Boosting", "sklearn GradientBoosting (squared loss) · raw target",
        P(tree_preprocessor(), GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, subsample=0.8, random_state=SEED)),
        {"model__max_depth": [4, 6]})
    add("G2", "Gradient Boosting", "sklearn GradientBoosting · log target",
        P(tree_preprocessor(), GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, subsample=0.8, random_state=SEED)),
        {"model__max_depth": [4, 6]}, log=True)
    add("G3", "Gradient Boosting", "HistGradientBoosting (squared loss) · log target",
        P(tree_preprocessor(), HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, random_state=SEED)),
        {"model__max_leaf_nodes": [31, 63], "model__l2_regularization": [0.0, 1.0]}, log=True)
    add("G4", "Gradient Boosting", "HistGradientBoosting (Poisson loss) · raw target",
        P(tree_preprocessor(), HistGradientBoostingRegressor(loss="poisson", max_iter=800, learning_rate=0.05, random_state=SEED)),
        {"model__max_leaf_nodes": [31, 63], "model__l2_regularization": [0.0, 1.0]})
    add("U2", "K-Means feature + GB", "G4 + K-Means weather-regime label (fit per fold)",
        regime_tree_pipeline(HistGradientBoostingRegressor(loss="poisson", max_iter=800, learning_rate=0.05,
                                                           max_leaf_nodes=63, random_state=SEED)))
    # Ensemble: average a log-linear model (extrapolates the year-on-year uplift
    # multiplicatively) with Poisson boosting (captures non-linear interactions).
    # Members use the hyperparameters selected for L6 and G4 by the same CV;
    # only the averaging weights are tuned here.
    ridge = log_target(P(poly_preprocessor(), Ridge(alpha=100)))
    ridge.set_params(regressor__prep__poly__pf__degree=3)
    gbm = P(tree_preprocessor(), HistGradientBoostingRegressor(loss="poisson", max_iter=800, learning_rate=0.05,
                                                               max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED))
    add("E1", "Ensemble (Ridge + GB)", "Weighted average of L6 Ridge and G4 Poisson boosting",
        VotingRegressor([("ridge", ridge), ("gbm", gbm)]), {"weights": [[1, 1], [1, 2], [1, 3]]})
    return E


# ---------------------------------------------------------------- metrics
def metrics(y, p):
    p = np.clip(p, 0, None)
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)),
            "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y), np.log1p(p))))}


SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}


def run_cv(exp, X, y, folds, n_jobs=2):
    t0 = time.time()
    gs = GridSearchCV(exp["est"], exp["grid"] or {}, cv=folds, scoring=SCORING,
                      refit="rmse", n_jobs=n_jobs, error_score="raise")
    gs.fit(X, y)
    r = gs.cv_results_
    i = gs.best_index_
    per_fold = [-r[f"split{k}_test_rmse"][i] for k in range(len(folds))]
    best = {k.replace("regressor__", "").replace("model__", "").replace("prep__poly__pf__", "poly_"): v
            for k, v in gs.best_params_.items()}
    return {
        "id": exp["id"], "family": exp["family"], "description": exp["desc"],
        "best_params": best if best else "defaults",
        "cv_rmse": -r["mean_test_rmse"][i], "cv_rmse_sd": float(np.std(per_fold)),
        "cv_mae": -r["mean_test_mae"][i], "cv_r2": r["mean_test_r2"][i],
        "fold_rmse": [round(v, 1) for v in per_fold], "n_configs": len(r["params"]),
        "fit_seconds": round(time.time() - t0, 1), "best_estimator": gs.best_estimator_,
    }
