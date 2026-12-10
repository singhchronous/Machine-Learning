# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 · Preprocessing, model experiments and evaluation
# **Team ItWorksLocally · Problem 4.6 Urban Bike-Sharing Demand Prediction**
#
# **Validation design (temporal).**
# * **Test set:** 1 Oct – 31 Dec 2012 (2,168 hours). It is never used for model selection or tuning.
# * **Development set:** 1 Jan 2011 – 30 Sep 2012 (15,211 hours).
# * **Model selection:** *expanding-window walk-forward CV* with 6 folds. Fold *k* trains on every hour
#   before month *k* and validates on month *k* (Apr, May, Jun, Jul, Aug, Sep 2012). Training data is always
#   strictly earlier than validation data, which is how the model would be used: trained on the past,
#   predicting the next month. Every fold's training set contains some 2012 data, so the `yr` level is
#   learnable. All preprocessing (scaling, one-hot encoding, PCA, K-Means) sits **inside** the pipeline
#   and is refitted on each training fold only.
# * **Primary metric:** RMSE on the original count scale. Operators care most about large errors in peak
#   hours, when stations empty or fill. We also report MAE, R² and RMSLE.

# %%
import sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src import plotstyle as ps
from src.features import (load_raw, add_features, make_xy, FEATURES, TREE_FEATURES, SEASON_NAMES,
                          WEATHER_NAMES, WEATHER_COLS, add_lag_features, TARGET)
from src.modeling import (chronological_split, walk_forward_folds, experiments, run_cv, metrics,
                          DEV_END, TEST_START, SEED)

FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
for d in (FIG, RES, MOD):
    d.mkdir(exist_ok=True)
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 70)

df = load_raw(ROOT / "data" / "hour.csv")
dev, test = chronological_split(df)
folds = walk_forward_folds(dev)
X_dev, y_dev = make_xy(dev)
X_test, y_test = make_xy(test)
print(f"development: {len(dev):,} hours ({dev.datetime.min():%d %b %Y} – {dev.datetime.max():%d %b %Y})")
print(f"test:        {len(test):,} hours ({test.datetime.min():%d %b %Y} – {test.datetime.max():%d %b %Y})")
print("features:", FEATURES)
for k, (tr, va) in enumerate(folds):
    print(f"fold {k+1}: train {len(tr):>6,} h up to {dev.datetime.iloc[tr].max():%Y-%m-%d} | validate {len(va)} h in {dev.datetime.iloc[va].min():%b %Y}")

# %%
fig, ax = plt.subplots(figsize=(10, 2.6))
for k, (tr, va) in enumerate(folds):
    y0 = len(folds) - k
    ax.barh(y0, (dev.datetime.iloc[tr].max() - dev.datetime.iloc[tr].min()).days, left=dev.datetime.iloc[tr].min(), height=.6, color="#c9dcf3")
    ax.barh(y0, (dev.datetime.iloc[va].max() - dev.datetime.iloc[va].min()).days, left=dev.datetime.iloc[va].min(), height=.6, color=ps.C[0])
ax.barh(0, (test.datetime.max() - test.datetime.min()).days, left=test.datetime.min(), height=.6, color=ps.C[1])
ax.set_yticks(list(range(len(folds), 0, -1)) + [0], [f"CV fold {k+1}" for k in range(len(folds))] + ["final test"])
ax.set_title("Walk-forward validation: light = train, blue = validate, orange = held-out test")
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "model_validation_scheme.png")
plt.show()

# %% [markdown]
# ## 1. Preprocessing summary (implemented in `src/features.py`)
# | Step | What | Why |
# |---|---|---|
# | Drop `casual`, `registered` | target components (sum exactly to `cnt`) | leakage |
# | Drop `instant`, raw `dteday` | row id / date string | not generalisable |
# | `weathersit` 4 → 3 | only 3 hours with code 4 | too rare to learn |
# | `hr_sin, hr_cos, doy_sin, doy_cos` | cyclic encodings | 23:00 is next to 00:00; 31 Dec next to 1 Jan |
# | `wd_hr` = workingday×100 + hr | interaction feature | commute vs leisure profiles (EDA §3, §8) |
# | `daypart` | night / peaks / midday / evening | coarse time block for linear models |
# | `wind_zero` | indicator for windspeed == 0 | 12.5% zeros look like missing readings |
# | One-hot + StandardScaler | linear models only | categorical codes are not ordinal quantities |
# | none (raw codes) | tree models | trees are scale-invariant and split codes directly |
# | log(1+cnt) target | linear models (and some trees, compared) | right-skewed, multiplicative effects, no negative predictions |
#
# Missing *hours* are not imputed: each row is an independent hour for the no-lag models. Outliers are
# real events, not errors, and are kept.

# %% [markdown]
# ## 2. Run every experiment with the same walk-forward CV

# %%
rows, fitted = [], {}
for exp in experiments():
    r = run_cv(exp, X_dev, y_dev, folds)
    fitted[r["id"]] = r.pop("best_estimator")
    rows.append(r)
    print(f"{r['id']:>3} {r['family']:<22} RMSE {r['cv_rmse']:7.1f} ± {r['cv_rmse_sd']:5.1f}  MAE {r['cv_mae']:6.1f}  R² {r['cv_r2']:6.3f}  ({r['n_configs']} configs, {r['fit_seconds']}s)  {r['best_params']}")
cv = pd.DataFrame(rows)

# %% [markdown]
# ### Extension: with recent-demand (lag) features
# This is a different, *nowcasting* problem setting: it assumes the operator knows the rentals 1 h, 24 h and
# 168 h earlier. Lags are computed on a complete hourly calendar so that the missing hours do not shift
# them. It is reported separately and **not** used in the app, which forecasts from weather and calendar only.

# %%
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
lag_df = add_lag_features(df)
lag_cols = ["lag_1", "lag_24", "lag_168"]
dev_l, test_l = chronological_split(lag_df)
Xl_dev = add_features(dev_l)[TREE_FEATURES + lag_cols]
Xl_test = add_features(test_l)[TREE_FEATURES + lag_cols]
lag_model = Pipeline([("prep", ColumnTransformer([("p", "passthrough", TREE_FEATURES + lag_cols)])),
                      ("model", HistGradientBoostingRegressor(loss="poisson", max_iter=800, learning_rate=0.05,
                                                              max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED))])
exp_lag = dict(id="X1", family="Extension (lags)", desc="G4 + demand 1h/24h/168h earlier (nowcasting setting)",
               est=lag_model, grid={})
r = run_cv(exp_lag, Xl_dev, dev_l[TARGET], folds)
fitted["X1"] = r.pop("best_estimator")
print(f"X1 RMSE {r['cv_rmse']:.1f} ± {r['cv_rmse_sd']:.1f}  MAE {r['cv_mae']:.1f}  R² {r['cv_r2']:.3f}")
cv_lag = pd.DataFrame([r])

# %% [markdown]
# ## 3. Consolidated model-comparison table (walk-forward CV, mean over 6 folds)

# %%
cv_all = pd.concat([cv, cv_lag], ignore_index=True)
show = cv_all[["id", "family", "description", "best_params", "cv_rmse", "cv_rmse_sd", "cv_mae", "cv_r2", "n_configs", "fit_seconds"]].copy()
show["best_params"] = show["best_params"].astype(str)
show.round(3).to_csv(RES / "cv_results.csv", index=False)
show.sort_values("cv_rmse").round({"cv_rmse": 1, "cv_rmse_sd": 1, "cv_mae": 1, "cv_r2": 3})

# %%
main = cv.sort_values("cv_rmse", ascending=False)
best_id = cv.loc[cv.cv_rmse.idxmin(), "id"]
fig, ax = plt.subplots(figsize=(9, 6))
colors = [ps.C[0] if i == best_id else "#b8b8b8" for i in main.id]
ax.barh(main.id + "  " + main.family, main.cv_rmse, xerr=main.cv_rmse_sd, color=colors, height=.65,
        error_kw=dict(ecolor="#666666", lw=1, capsize=2))
for yv, (v, s) in enumerate(zip(main.cv_rmse, main.cv_rmse_sd)):
    ax.text(v + s + 3, yv, f"{v:.0f}", va="center", fontsize=8, color=ps.TEXT2)
ax.set(title="Walk-forward CV RMSE (lower is better; bar = ±1 SD across folds)", xlabel="RMSE (rentals per hour)")
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "model_comparison.png")
plt.show()
print("selected model:", best_id, cv.loc[cv.id == best_id, "description"].item())

# %% [markdown]
# **Observations from the comparison.**
# * **Baselines.** Predicting the global mean gives RMSE ≈ 249. Predicting the mean of each
#   working-day × hour cell already reaches ≈ 160 (R² ≈ 0.49): the calendar structure alone explains about
#   half of the variance.
# * **Linear family. Each preprocessing step pays off.** OLS on raw integer codes (L1, ≈ 188) treats
#   `hr` = 17 as "17 units of hour", which is meaningless for a two-peaked pattern. Moving only to a log
#   target on raw codes makes it *worse* (L2, ≈ 220): exponentiating a mis-specified linear predictor blows
#   up errors. One-hot encoding (L3, ≈ 143) → + hour × working-day interaction (L4, ≈ 121) → + polynomial
#   weather terms (L5, ≈ 96) → **Ridge** on degree-3 terms (L6, ≈ 76). Regularisation matters: unregularised
#   L4/L5 have very unstable folds (SD ≈ 27–40). Their log-linear predictions overshoot in May–June, because
#   warm × peak-hour × 2012 effects multiply once exponentiated. **Lasso** (L7, ≈ 80) keeps about half of the
#   features and has the most stable folds of the linear models. **Bayesian Ridge** (L8, ≈ 94) estimates a
#   small penalty from the data and behaves almost like OLS.
# * **PCA + linear regression** (U1) is best with the most components tried (80) and is no better than L4.
#   With ~115 columns and 15k rows there is no dimensionality problem to solve, and the one-hot calendar
#   space is not low-rank. PCA only discards signal here, so it is not used in the final model.
# * **Trees.** A single tree (depth 12) matches Ridge (≈ 76). Bagging (≈ 65) and Random Forest (≈ 63) cut the
#   variance, and RF's feature subsampling (max_features = 0.6) helps slightly more. A log target *hurts*
#   the forest (T4, ≈ 67): averaging trees in log space gives a geometric mean, which under-predicts peaks.
# * **Gradient boosting is the strongest family** (≈ 56–58) whatever the implementation. Poisson loss on
#   raw counts (G4) ties with squared loss on log counts (G2). Poisson suits count data: non-negative, with
#   variance that grows with the mean.
# * **K-Means weather-regime feature** (U2) does not help: the trees already split on the raw weather
#   variables, so the cluster label adds no new information.
# * **Ensemble E1** (Ridge + Poisson GB) has the lowest mean CV RMSE and a lower fold SD than G4. Its margin
#   over G4 is small, inside one fold SD, so the two are essentially tied on accuracy. We select E1 by the
#   pre-defined rule (lowest mean CV RMSE). Its extra stability, and the test-period behaviour shown below,
#   support that choice.
# * **Lag features** (X1, ≈ 47) are clearly better, but they answer a different question (next-hour
#   nowcasting with a live feed), so they are excluded from the deployed model.

# %% [markdown]
# ## 4. OLS inference (statsmodels) — interpretable linear model
# A clean, non-redundant specification for inference: log(1+cnt) on working-day×hour cells, month, year,
# holiday, weather category and continuous weather. `atemp` is dropped (VIF ≈ 44 with `temp`).
# Fitted on the development set.

# %%
import statsmodels.formula.api as smf
dd = add_features(dev).assign(log_cnt=np.log1p(dev.cnt), temp_c=dev.temp * 41, hum_pct=dev.hum * 100, wind_kmh=dev.windspeed * 67)
ols = smf.ols("log_cnt ~ C(wd_hr) + C(mnth) + yr + holiday + C(weathersit) + temp_c + I(temp_c**2) + hum_pct + wind_kmh + wind_zero", data=dd).fit()
print(f"R² (log scale) = {ols.rsquared:.3f}, adj R² = {ols.rsquared_adj:.3f}, condition number = {ols.condition_number:.0f}")
keep = ["yr", "holiday", "C(weathersit)[T.2]", "C(weathersit)[T.3]", "temp_c", "I(temp_c ** 2)", "hum_pct", "wind_kmh", "wind_zero"]
coef = pd.DataFrame({"coef": ols.params[keep], "p_value": ols.pvalues[keep],
                     "effect_%": 100 * (np.exp(ols.params[keep]) - 1)})
coef.round(4).to_csv(RES / "ols_coefficients.csv")
coef.round(4)

# %% [markdown]
# **Reading the OLS (log-scale coefficients → % effects, all else equal).** 2012 has ≈ 60% higher demand
# than 2011. Rain/snow cuts demand by ≈ 44% vs clear weather, and mist by ≈ 7%. A public holiday cuts it by
# ≈ 15% beyond the weekend/weekday cell. Each extra 10 percentage points of humidity costs ≈ 3%. The
# temperature effect is concave (positive linear, negative squared term), which matches the inverted U in
# the EDA. The very large condition number reflects the many dummy variables, so individual hour-cell
# coefficients should not be over-interpreted.

# %% [markdown]
# ## 5. Lasso sparsity

# %%
lasso = fitted["L7"].regressor_.named_steps["model"]
names = fitted["L7"].regressor_.named_steps["prep"].get_feature_names_out()
nz = pd.Series(lasso.coef_, index=names)
print(f"Lasso kept {(nz != 0).sum()} of {len(nz)} features (alpha={lasso.alpha})")
print("examples of zeroed features:", list(nz[nz == 0].index[:12]))

# %% [markdown]
# ## 6. Held-out test evaluation (Q4 2012) — selected model plus reference models
# Models are refitted on the full development set with their CV-selected hyperparameters, then scored once
# on the test set. The test results are **reported, not used for selection**.

# %%
ref_ids = ["B1", "L4", "L6", "T1", "T2", "T3", "G1", "G3", "G4"]
if best_id not in ref_ids:
    ref_ids.append(best_id)
sandy = test.dteday.isin(pd.to_datetime(["2012-10-29", "2012-10-30"])).values
test_rows, test_pred = [], {}
for mid in ref_ids:
    m = clone(fitted[mid]).fit(X_dev, y_dev)
    p = np.clip(m.predict(X_test), 0, None)
    test_pred[mid] = p
    row = {"id": mid, "family": cv.loc[cv.id == mid, "family"].item(), **metrics(y_test, p)}
    row["RMSE_excl_Sandy"] = metrics(y_test[~sandy], p[~sandy])["RMSE"]
    test_rows.append(row)
m = clone(fitted["X1"]).fit(Xl_dev, dev_l[TARGET])
p = np.clip(m.predict(Xl_test), 0, None)
test_rows.append({"id": "X1", "family": "Extension (lags)", **metrics(test_l[TARGET], p),
                  "RMSE_excl_Sandy": metrics(test_l[TARGET][~sandy], p[~sandy])["RMSE"]})
test_res = pd.DataFrame(test_rows).merge(cv[["id", "cv_rmse"]], on="id", how="left")
test_res.round(3).to_csv(RES / "test_results.csv", index=False)
test_res.round({"RMSE": 1, "MAE": 1, "R2": 3, "RMSLE": 3, "RMSE_excl_Sandy": 1, "cv_rmse": 1})

# %% [markdown]
# **Observations (test).**
# * Every **tree-based** model does worse on test than in CV (e.g. G4: 56 → 70 RMSE) and is biased low: it
#   *under*-predicts Q4 2012. The linear models and the baseline do *not* degrade (L4: 121 → 70). The cause is **growth plus extrapolation**: the training data contains no
#   2012 autumn. A tree can only reproduce levels it has seen, so for Oct–Dec 2012 it falls back towards
#   autumn-2011 levels plus whatever "2012" splits it learned for other seasons. A log-linear model applies
#   a single multiplicative `yr` effect to every season, so it extrapolates the growth more naturally. This
#   is why L4 looks poor in CV but competitive on test, and why the Ridge + GB ensemble does well on both.
# * The test ranking differs from the CV ranking. We do **not** switch models based on test results: that
#   would turn the test set into a validation set and make the reported score optimistic.
# * Hurricane Sandy (29–30 Oct) barely changes RMSE, because 36 of those 48 hours are missing from the file.

# %% [markdown]
# ## 7. Residual analysis of the selected model (test set)

# %%
final_dev = clone(fitted[best_id]).fit(X_dev, y_dev)
p = test_pred[best_id]
res = y_test.values - p
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].scatter(y_test, p, s=5, alpha=.35, color=ps.C[0])
lim = max(y_test.max(), p.max())
ax[0].plot([0, lim], [0, lim], color="#999999", lw=1, ls="--")
ax[0].set(title="Predicted vs actual", xlabel="actual", ylabel="predicted")
ax[1].scatter(p, res, s=5, alpha=.35, color=ps.C[0])
ax[1].axhline(0, color="#999999", lw=1)
ax[1].set(title="Residuals vs predicted (fan shape)", xlabel="predicted", ylabel="actual − predicted")
hb = pd.DataFrame({"hr": test.hr, "res": res})
ax[2].boxplot([hb[hb.hr == h].res for h in range(24)], showfliers=False, widths=.6,
              boxprops=dict(color=ps.C[0]), medianprops=dict(color=ps.C[1]), whiskerprops=dict(color=ps.C[0]), capprops=dict(color=ps.C[0]))
ax[2].set_xticks(range(1, 25, 2), range(0, 24, 2))
ax[2].axhline(0, color="#999999", lw=1)
ax[2].set(title="Residuals by hour", xlabel="hour", ylabel="actual − predicted")
fig.savefig(FIG / "residuals.png")
plt.show()
print(f"mean residual (bias): {res.mean():.1f}; median: {np.median(res):.1f}")

# %%
fig, ax = plt.subplots(2, 1, figsize=(11, 5.4), sharey=True)
for a, (s, e, t) in zip(ax, [("2012-11-05", "2012-11-12", "Typical week (5–11 Nov 2012)"),
                              ("2012-10-25", "2012-11-01", "Hurricane Sandy week (25–31 Oct 2012)")]):
    # re-index to every hour so that missing hours show as gaps instead of straight lines
    ts = pd.DataFrame({"actual": y_test.values, "pred": p}, index=test.datetime)
    ts = ts.reindex(pd.date_range(s, e, freq="h", inclusive="left"))
    a.plot(ts.index, ts.actual, color=ps.TEXT2, lw=1.2, label="actual")
    a.plot(ts.index, ts.pred, color=ps.C[0], lw=1.6, label="predicted")
    a.set_title(t)
    a.set_ylabel("rentals per hour")
ax[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "test_timeseries.png")
plt.show()

# %% [markdown]
# **Observations (residuals).** The errors fan out as predictions grow (heteroscedastic): absolute errors
# are largest in the evening peak, which is expected for count data and supports Poisson/log modelling.
# Residuals are positive on average (under-prediction, see above), mostly in the commuting peaks. In the
# Sandy week the file has no rows for most of the shutdown (gaps in the plot). On 30 Oct, when the system
# reopened, the model predicts a normal evening peak (~400) while actual demand stayed near 100–150. Weather
# codes alone cannot represent a city-wide shutdown and its after-effects.

# %% [markdown]
# ## 8. Does performance change across weather, seasons and time periods?
# Out-of-fold walk-forward predictions (Apr–Sep 2012: spring/summer) are combined with test predictions
# (Oct–Dec 2012: fall/early winter), so every season and weather type is scored on data the model had
# not seen. Because absolute errors grow with demand, we also report **relative MAE** (MAE ÷ mean demand).

# %%
oof = []
for k, (tr, va) in enumerate(folds):
    m = clone(fitted[best_id]).fit(X_dev.iloc[tr], y_dev.iloc[tr])
    oof.append(pd.DataFrame({"idx": va, "pred": np.clip(m.predict(X_dev.iloc[va]), 0, None)}))
oof = pd.concat(oof)
seg = pd.concat([
    add_features(dev.iloc[oof.idx]).assign(pred=oof.pred.values, period="CV (Apr–Sep 2012)"),
    add_features(test).assign(pred=p, period="Test (Oct–Dec 2012)"),
], ignore_index=True)
seg["season_name"] = seg.season.map(SEASON_NAMES)
seg["weather"] = seg.weathersit.map({1: "Clear", 2: "Mist/cloudy", 3: "Rain/snow"})
seg["day_type"] = seg.workingday.map({1: "Working day", 0: "Weekend/holiday"})
seg["month"] = seg.datetime.dt.strftime("%Y-%m")
# weather regimes: K-Means fitted on the development period only (same 4 regimes as EDA)
from src.features import WeatherRegime
wr = WeatherRegime(4).fit(dev)
centers = pd.DataFrame(wr.scaler_.inverse_transform(wr.km_.cluster_centers_), columns=WEATHER_COLS)
def regime_name(c):
    t, h = c.temp * 41, c.hum * 100
    return f"{'hot' if t > 26 else 'mild' if t > 15 else 'cool'} & {'humid' if h > 65 else 'dry'}"
names = {i: f"R{i}: {regime_name(c)}" for i, c in centers.iterrows()}
seg["regime"] = wr.transform(seg)["weather_regime"].map(names)

def seg_table(col):
    g = seg.groupby(col).apply(lambda d: pd.Series({"hours": len(d), "mean_actual": d.cnt.mean(),
        "RMSE": np.sqrt(((d.cnt - d.pred) ** 2).mean()), "MAE": (d.cnt - d.pred).abs().mean(),
        "bias": (d.cnt - d.pred).mean()}), include_groups=False)
    g["rel_MAE_%"] = 100 * g.MAE / g.mean_actual
    return g.round(1)

seg_tabs = {c: seg_table(c) for c in ["season_name", "weather", "regime", "day_type", "daypart", "period"]}
pd.concat(seg_tabs, names=["segment", "level"]).to_csv(RES / "segment_performance.csv")
for c, t in seg_tabs.items():
    print(f"\n--- by {c} ---"); print(t)

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, c, t in [(ax[0], "season_name", "Season"), (ax[1], "weather", "Weather situation"), (ax[2], "daypart", "Time of day")]:
    tb = seg_tabs[c]
    if c == "season_name":
        tb = tb.reindex([s for s in ["Spring", "Summer", "Fall", "Winter"] if s in tb.index])
    if c == "daypart":
        tb = tb.reindex(["night", "morning_peak", "midday", "evening_peak", "late_evening"])
    a.bar(tb.index, tb["rel_MAE_%"], color=ps.C[0], width=.6)
    for i, (v, r_) in enumerate(zip(tb["rel_MAE_%"], tb["RMSE"])):
        a.text(i, v + .5, f"{v:.0f}%\nRMSE {r_:.0f}", ha="center", fontsize=7.5, color=ps.TEXT2)
    a.set(title=t, ylabel="MAE as % of mean demand")
    a.tick_params(axis="x", labelsize=8, rotation=15)
    a.set_ylim(0, tb["rel_MAE_%"].max() * 1.3)
fig.savefig(FIG / "segment_performance.png")
plt.show()

# %%
mon = seg.groupby("month").apply(lambda d: pd.Series({"RMSE": np.sqrt(((d.cnt - d.pred) ** 2).mean()),
                                                      "rel_MAE": 100 * (d.cnt - d.pred).abs().mean() / d.cnt.mean()}), include_groups=False)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(mon.index, mon.rel_MAE, marker="o", ms=5, color=ps.C[0])
ax.axvline(5.5, color="#999999", ls="--", lw=1)
ax.text(5.6, mon.rel_MAE.max(), "test →", color=ps.TEXT2, fontsize=8, va="top")
ax.set(title="Relative MAE by month (Apr–Sep: walk-forward CV; Oct–Dec: test)", ylabel="MAE as % of mean")
fig.savefig(FIG / "monthly_error.png")
plt.show()
mon.round(1)

# %% [markdown]
# **Observations (segments).**
# * **Weather:** relative error is lowest in clear weather (~13%), higher in mist (~17%) and highest in
#   rain/snow (~39%). Rain hours are rare (7% of hours), and an hourly weather *category* cannot say whether
#   it rained for five minutes or the whole hour. Demand also drops sharply and unevenly when it rains.
# * **Season / period:** errors are lowest in late spring and summer (~11–14%) and rise through Nov–Dec
#   (~23–25%). Those months are furthest from the training data, have the lowest demand (so relative error is
#   larger) and include the holiday period. "Winter" in the scored data is only 21–31 Dec 2012.
# * **Time of day:** the evening peak has the largest absolute RMSE. Relative error is fairly even across the
#   day, except at night, where counts are tiny.
# * **Day type:** working days and weekends perform similarly once demand level is taken into account.
#
# So model performance **does** depend on weather and time period. This is why the app shows an error range
# and the report lists these conditions as limitations.

# %% [markdown]
# ## 9. Feature importance of the selected model
# Permutation importance on the **test** set: the increase in RMSE when one feature's values are shuffled.
# This is model-agnostic and measured on unseen data.

# %%
pi = permutation_importance(final_dev, X_test, y_test, n_repeats=5, random_state=SEED,
                            scoring="neg_root_mean_squared_error", n_jobs=2)
imp = pd.DataFrame({"feature": X_test.columns, "importance": pi.importances_mean, "sd": pi.importances_std})
imp = imp[imp.feature.isin(TREE_FEATURES)].sort_values("importance", ascending=False)
imp.round(2).to_csv(RES / "feature_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4.6))
top = imp.head(14).iloc[::-1]
ax.barh(top.feature, top.importance, xerr=top.sd, color=ps.C[0], height=.6, error_kw=dict(ecolor="#666666", lw=1))
ax.set(title="Permutation importance (test set)", xlabel="increase in RMSE when shuffled")
ax.grid(axis="y", visible=False)
fig.savefig(FIG / "feature_importance.png")
plt.show()
imp.round(2).head(14)

# %% [markdown]
# **Observations (importance).** Hour of day and the working-day × hour interaction dominate, followed by
# temperature, the cyclic hour terms, the day-of-year (seasonal) terms and humidity. Two caveats:
# (1) correlated features share importance (hr / wd_hr / hr_sin / hr_cos; temp / atemp), so each one's
# score understates the group. (2) `yr` scores ≈ 0 **only because it is constant (= 2012) in the test set**,
# so shuffling it changes nothing. Its real effect (+60% in the OLS) is large.

# %% [markdown]
# ## 10. Save the deployment model
# Hyperparameters were chosen by walk-forward CV and evaluated once on the test set (above). For deployment
# the same pipeline (preprocessing + model) is refitted on **all** 2011–2012 data, so the app uses the most
# recent demand level.

# %%
X_all, y_all = make_xy(df)
final_all = clone(fitted[best_id]).fit(X_all, y_all)
joblib.dump(final_all, MOD / "final_model.joblib", compress=3)
# lightweight linear model for the app's side-by-side comparison
lin_all = clone(fitted["L6"]).fit(X_all, y_all)
joblib.dump(lin_all, MOD / "linear_model.joblib", compress=3)
# residual quantiles by predicted-demand band, from test residuals, to show an empirical uncertainty band in the app
bands = pd.cut(p, [-1, 50, 150, 300, 500, 2000])
q = pd.DataFrame({"band": bands, "res": res}).groupby("band", observed=True).res.quantile([.1, .9]).unstack()
interval = [{"lo": float(iv.left), "hi": float(iv.right), "q10": float(r[0.1]), "q90": float(r[0.9])} for iv, r in q.iterrows()]
best_row = cv.loc[cv.id == best_id].iloc[0]
tr_best = test_res.loc[test_res.id == best_id].iloc[0]
meta = {
    "model_id": best_id, "family": best_row.family, "description": best_row.description,
    "best_params": str(best_row.best_params), "features": FEATURES,
    "cv": {"RMSE": round(best_row.cv_rmse, 2), "MAE": round(best_row.cv_mae, 2), "R2": round(best_row.cv_r2, 4)},
    "test": {k: round(float(tr_best[k]), 4) for k in ["RMSE", "MAE", "R2", "RMSLE", "RMSE_excl_Sandy"]},
    "deployment_training_data": "2011-01-01 to 2012-12-31 (17,379 hours)",
    "residual_interval_by_prediction": interval,
    "sklearn_version": sklearn.__version__,
}
(MOD / "metadata.json").write_text(json.dumps(meta, indent=2))
pd.DataFrame({"datetime": test.datetime, "actual": y_test.values, "predicted": p}).to_csv(RES / "test_predictions.csv", index=False)
print(json.dumps(meta, indent=2)[:1500])
