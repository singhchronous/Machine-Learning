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
# # 03 · Overfitting and validity checks
# **Team ItWorksLocally · Problem 4.6**
#
# Every model is rebuilt with the hyperparameters chosen in notebook 02 (read from `results/cv_results.csv`).
# This notebook checks: training vs validation error for every model, test error for every model, tuning curves
# (tree depth, regularisation strength, number of boosting iterations / trees, ensemble weight), how much history
# the final model needs, and how uncertain the test comparison is.

# %%
import sys, pathlib, ast, warnings
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from src import plotstyle as ps
from src.features import load_raw, make_xy, linear_preprocessor
from src.modeling import chronological_split, walk_forward_folds, experiments, metrics, SEED

FIG, RES = ROOT / "figures", ROOT / "results"
df = load_raw(ROOT / "data" / "hour.csv")
dev, test = chronological_split(df)
folds = walk_forward_folds(dev)
X_dev, y_dev = make_xy(dev)
X_test, y_test = make_xy(test)
cv = pd.read_csv(RES / "cv_results.csv")
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.clip(p, 0, None)) ** 2)))


def rebuild(exp, best):
    """Re-create the CV-selected estimator from the short parameter names saved in notebook 02."""
    est = clone(exp["est"])
    if best == "defaults":
        return est
    params = {}
    for k, v in ast.literal_eval(best).items():
        if k == "poly_degree":
            key = "prep__poly__pf__degree"
        elif k in ("pca__n_components", "weights"):
            key = k
        else:
            key = f"model__{k}"
        params[("regressor__" + key) if exp["log"] and k != "weights" else key] = v
    return est.set_params(**params)


EXP = {e["id"]: e for e in experiments()}
best = {r.id: rebuild(EXP[r.id], r.best_params) for r in cv.itertuples() if r.id in EXP}
print(len(best), "models rebuilt")

# %% [markdown]
# ## 1. Training vs validation vs test error for every model
# *Train* = RMSE on the data the model was fitted on, averaged over the 6 walk-forward training sets.
# *CV* = mean walk-forward validation RMSE (from notebook 02, recomputed here as a check).
# *Test* = refit on the full development set (Jan 2011 – Sep 2012), scored on Oct–Dec 2012.

# %%
rows = []
for mid, est in best.items():
    tr_r, va_r = [], []
    for tr, va in folds:
        m = clone(est).fit(X_dev.iloc[tr], y_dev.iloc[tr])
        tr_r.append(rmse(y_dev.iloc[tr], m.predict(X_dev.iloc[tr])))
        va_r.append(rmse(y_dev.iloc[va], m.predict(X_dev.iloc[va])))
    m = clone(est).fit(X_dev, y_dev)
    pt = np.clip(m.predict(X_test), 0, None)
    tm = metrics(y_test, pt)
    rows.append({"id": mid, "family": EXP[mid]["family"], "train_rmse": np.mean(tr_r), "cv_rmse": np.mean(va_r),
                 "cv_check": float(cv.loc[cv.id == mid, "cv_rmse"].iloc[0]),
                 "test_rmse": tm["RMSE"], "test_mae": tm["MAE"], "test_r2": tm["R2"],
                 "test_bias": float(np.mean(y_test - pt)), "pred_over_actual": float(pt.mean() / y_test.mean())})
    print(f"{mid}: train {np.mean(tr_r):6.1f}  cv {np.mean(va_r):6.1f}  test {tm['RMSE']:6.1f}")
gap = pd.DataFrame(rows)
gap["cv_minus_train"] = gap.cv_rmse - gap.train_rmse
gap["test_minus_cv"] = gap.test_rmse - gap.cv_rmse
assert np.allclose(gap.cv_rmse, gap.cv_check, atol=0.05), "CV scores do not reproduce notebook 02"
gap.drop(columns="cv_check").round(3).to_csv(RES / "overfit_gaps.csv", index=False)
gap.drop(columns="cv_check").round(1)

# %% [markdown]
# **Rank of the one-hot design.** U1 (PCA + linear regression) gives exactly the L4 score. The linear design
# matrix has 115 columns but many are redundant (`wd_hr` determines `hr` and `workingday`; `daypart` is a
# function of `hr`; `season` is almost determined by `mnth`), so its rank is lower and 80 components already span it.

# %%
Z = linear_preprocessor().fit_transform(X_dev)
print("columns:", Z.shape[1], " numerical rank:", np.linalg.matrix_rank(Z))

# %%
order = gap.sort_values("cv_rmse", ascending=False)
fig, ax = plt.subplots(figsize=(8.5, 6.2))
yv = np.arange(len(order))
ax.barh(yv, order.cv_rmse, color=[ps.C[1] if i == "E1" else ps.C[0] for i in order.id], height=.6, label="walk-forward CV RMSE")
ax.scatter(order.test_rmse, yv, marker="D", s=30, color=ps.C[2], zorder=3, label="test RMSE (Oct–Dec 2012)")
ax.scatter(order.train_rmse, yv, marker="|", s=120, color=ps.TEXT, zorder=3, label="training RMSE")
ax.set_yticks(yv, order.id + "  " + order.family, fontsize=8)
ax.set(xlabel="RMSE (rentals per hour)", title="Training, validation and test error of every model")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8)
fig.savefig(FIG / "overfit_train_cv_test.png")
plt.show()

# %% [markdown]
# ## 2. Decision tree depth: the bias–variance trade-off

# %%
depths = [2, 4, 6, 8, 10, 12, 14, 16, 20, None]
dt_rows = []
for d in depths:
    est = clone(best["T1"]).set_params(model__max_depth=d)
    tr_r, va_r = [], []
    for tr, va in folds:
        m = est.fit(X_dev.iloc[tr], y_dev.iloc[tr])
        tr_r.append(rmse(y_dev.iloc[tr], m.predict(X_dev.iloc[tr])))
        va_r.append(rmse(y_dev.iloc[va], m.predict(X_dev.iloc[va])))
    dt_rows.append({"max_depth": "None" if d is None else d, "train": np.mean(tr_r), "cv": np.mean(va_r)})
dtc = pd.DataFrame(dt_rows)
dtc.round(1).to_csv(RES / "curve_tree_depth.csv", index=False)
dtc.round(1)

# %% [markdown]
# ## 3. Regularisation paths (Ridge, Lasso)

# %%
def cv_curve(est, name, values):
    out = []
    for v in values:
        e = clone(est).set_params(**{name: v})
        out.append(np.mean([rmse(y_dev.iloc[va], e.fit(X_dev.iloc[tr], y_dev.iloc[tr]).predict(X_dev.iloc[va])) for tr, va in folds]))
    return out

alphas_r = [0.1, 1, 3, 10, 30, 100, 300, 1000]
ridge_cv = cv_curve(best["L6"], "regressor__model__alpha", alphas_r)
alphas_l = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
lasso_cv = cv_curve(best["L7"], "regressor__model__alpha", alphas_l)
reg = pd.concat([pd.DataFrame({"model": "Ridge (degree 3)", "alpha": alphas_r, "cv_rmse": ridge_cv}),
                 pd.DataFrame({"model": "Lasso (degree 2)", "alpha": alphas_l, "cv_rmse": lasso_cv})])
reg.round(2).to_csv(RES / "curve_regularisation.csv", index=False)
reg.round(1)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
x = [str(v) for v in dtc.max_depth]
ax[0].plot(x, dtc.train, marker="o", ms=4, color=ps.C[0], label="training")
ax[0].plot(x, dtc.cv, marker="o", ms=4, color=ps.C[1], label="walk-forward CV")
ax[0].axvline(x.index("12"), color="#999999", ls="--", lw=1)
ax[0].set(title="Decision tree: RMSE vs max_depth", xlabel="max_depth", ylabel="RMSE")
ax[0].legend()
ax[1].plot(alphas_r, ridge_cv, marker="o", ms=4, color=ps.C[0], label="Ridge (degree-3 weather terms)")
ax[1].plot(alphas_l, lasso_cv, marker="o", ms=4, color=ps.C[2], label="Lasso (degree-2 weather terms)")
ax[1].set_xscale("log")
ax[1].set(title="Linear models: CV RMSE vs regularisation α", xlabel="α (log scale)", ylabel="walk-forward CV RMSE")
ax[1].legend()
fig.savefig(FIG / "curve_depth_regularisation.png")
plt.show()

# %% [markdown]
# ## 4. Number of boosting iterations and number of trees

# %%
its = np.array([25, 50, 100, 200, 300, 400, 600, 800, 1200, 1600])
g4 = clone(best["G4"]).set_params(model__max_iter=1600, model__early_stopping=False)
tr_curve, va_curve = np.zeros(len(its)), np.zeros(len(its))
for tr, va in folds:
    m = g4.fit(X_dev.iloc[tr], y_dev.iloc[tr])
    Xt_tr = m.named_steps["prep"].transform(X_dev.iloc[tr]); Xt_va = m.named_steps["prep"].transform(X_dev.iloc[va])
    st_tr = list(m.named_steps["model"].staged_predict(Xt_tr)); st_va = list(m.named_steps["model"].staged_predict(Xt_va))
    for j, n in enumerate(its):
        tr_curve[j] += rmse(y_dev.iloc[tr], st_tr[n - 1]) / len(folds)
        va_curve[j] += rmse(y_dev.iloc[va], st_va[n - 1]) / len(folds)
gb_c = pd.DataFrame({"iterations": its, "train": tr_curve, "cv": va_curve})

trees = [10, 25, 50, 100, 200, 300, 500]
rf_tr, rf_va = np.zeros(len(trees)), np.zeros(len(trees))
for tr, va in folds:
    rf = clone(best["T3"]).set_params(model__warm_start=True, model__n_jobs=2)
    for j, n in enumerate(trees):
        rf.set_params(model__n_estimators=n).fit(X_dev.iloc[tr], y_dev.iloc[tr])
        rf_tr[j] += rmse(y_dev.iloc[tr], rf.predict(X_dev.iloc[tr])) / len(folds)
        rf_va[j] += rmse(y_dev.iloc[va], rf.predict(X_dev.iloc[va])) / len(folds)
rf_c = pd.DataFrame({"trees": trees, "train": rf_tr, "cv": rf_va})
gb_c.round(2).to_csv(RES / "curve_boosting_iterations.csv", index=False)
rf_c.round(2).to_csv(RES / "curve_rf_trees.csv", index=False)
print(gb_c.round(1)); print(rf_c.round(1))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
ax[0].plot(gb_c.iterations, gb_c.train, marker="o", ms=4, color=ps.C[0], label="training")
ax[0].plot(gb_c.iterations, gb_c.cv, marker="o", ms=4, color=ps.C[1], label="walk-forward CV")
ax[0].axvline(800, color="#999999", ls="--", lw=1)
ax[0].set(title="HistGradientBoosting (Poisson): RMSE vs iterations", xlabel="boosting iterations", ylabel="RMSE")
ax[0].legend()
ax[1].plot(rf_c.trees, rf_c.train, marker="o", ms=4, color=ps.C[0], label="training")
ax[1].plot(rf_c.trees, rf_c.cv, marker="o", ms=4, color=ps.C[1], label="walk-forward CV")
ax[1].axvline(300, color="#999999", ls="--", lw=1)
ax[1].set(title="Random forest: RMSE vs number of trees", xlabel="trees")
ax[1].legend()
fig.savefig(FIG / "curve_iterations_trees.png")
plt.show()

# %% [markdown]
# ## 5. Ensemble weight path (Ridge vs gradient boosting)
# The VotingRegressor prediction is a weighted average of its two members, so the CV RMSE for any weight can be
# computed from the members' out-of-fold predictions.

# %%
ridge_m, gb_m = best["E1"].estimators
oof_r, oof_g, oof_y = [], [], []
for tr, va in folds:
    oof_r.append(clone(ridge_m[1]).fit(X_dev.iloc[tr], y_dev.iloc[tr]).predict(X_dev.iloc[va]))
    oof_g.append(clone(gb_m[1]).fit(X_dev.iloc[tr], y_dev.iloc[tr]).predict(X_dev.iloc[va]))
    oof_y.append(y_dev.iloc[va].values)
w_gb = np.round(np.linspace(0, 1, 21), 2)
w_rows = [{"gb_weight": w, "cv_rmse": np.mean([rmse(yy, (1 - w) * r + w * g) for r, g, yy in zip(oof_r, oof_g, oof_y)])} for w in w_gb]
wp = pd.DataFrame(w_rows)
wp.round(2).to_csv(RES / "curve_ensemble_weight.csv", index=False)
print(wp.loc[wp.cv_rmse.idxmin()])
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.plot(wp.gb_weight, wp.cv_rmse, marker="o", ms=3.5, color=ps.C[0])
for w, lab in [(0.5, "1:1"), (2 / 3, "1:2"), (0.75, "1:3 (selected)")]:
    ax.axvline(w, color="#bbbbbb", ls="--", lw=1)
    ax.text(w, wp.cv_rmse.max(), lab, fontsize=7.5, color=ps.TEXT2, rotation=90, va="top", ha="right")
ax.set(title="Ensemble: CV RMSE vs weight on gradient boosting", xlabel="weight on GB (0 = Ridge only, 1 = GB only)", ylabel="walk-forward CV RMSE")
fig.savefig(FIG / "curve_ensemble_weight.png")
plt.show()

# %% [markdown]
# ## 6. How much history does the final model need?
# The final model is retrained on the most recent *k* months before October 2012 and scored on the test set.

# %%
hist_rows = []
for k in [3, 6, 9, 12, 15, 21]:
    start = pd.Timestamp("2012-10-01") - pd.DateOffset(months=k)
    mk = (dev.datetime >= start).values
    m = clone(best["E1"]).fit(X_dev[mk], y_dev[mk])
    p = np.clip(m.predict(X_test), 0, None)
    hist_rows.append({"months": k, "train_hours": int(mk.sum()), "train_rmse": rmse(y_dev[mk], m.predict(X_dev[mk])),
                      "test_rmse": rmse(y_test, p), "test_bias": float(np.mean(y_test - p))})
hist = pd.DataFrame(hist_rows)
hist.round(1).to_csv(RES / "curve_training_window.csv", index=False)
hist.round(1)

# %% [markdown]
# ## 7. Is the test difference between models real? (block bootstrap)
# Test hours are resampled in whole days (hours within a day are correlated), 2,000 times.

# %%
rng = np.random.default_rng(SEED)
days = test.dteday.values
uniq = np.unique(days)
idx_by_day = [np.where(days == d)[0] for d in uniq]
preds = {mid: np.clip(clone(best[mid]).fit(X_dev, y_dev).predict(X_test), 0, None) for mid in ["E1", "G4", "L6", "T3"]}
yt = y_test.values
boot = {k: [] for k in ["E1", "G4", "L6", "T3", "E1-G4", "E1-L6"]}
for _ in range(2000):
    ii = np.concatenate([idx_by_day[j] for j in rng.integers(0, len(uniq), len(uniq))])
    r = {mid: rmse(yt[ii], p[ii]) for mid, p in preds.items()}
    for mid in preds:
        boot[mid].append(r[mid])
    boot["E1-G4"].append(r["E1"] - r["G4"]); boot["E1-L6"].append(r["E1"] - r["L6"])
bt = pd.DataFrame({k: {"point": (rmse(yt, preds[k]) if k in preds else rmse(yt, preds["E1"]) - rmse(yt, preds[k.split("-")[1]])),
                       "lo_2.5": np.percentile(v, 2.5), "hi_97.5": np.percentile(v, 97.5),
                       "P(<0)": np.mean(np.array(v) < 0)} for k, v in boot.items()}).T
bt.round(2).to_csv(RES / "bootstrap_test.csv")
bt.round(2)

# %% [markdown]
# ## 8. Validity checks (leakage, folds, saved model)

# %%
checks = {}
checks["max train time < min validation time, every fold"] = all(dev.datetime.iloc[tr].max() < dev.datetime.iloc[va].min() for tr, va in folds)
checks["test starts after development ends"] = dev.datetime.max() < test.datetime.min()
checks["casual/registered absent from features"] = not ({"casual", "registered"} & set(X_dev.columns))
import joblib
fm = joblib.load(ROOT / "models" / "final_model.joblib")
X_all, y_all = make_xy(df)
p_all = fm.predict(X_all)
checks["saved model loads and predicts finite, non-negative values"] = bool(np.isfinite(p_all).all() and (p_all >= 0).all())
checks["saved model in-sample RMSE (all 2011–2012)"] = round(rmse(y_all, p_all), 1)
pd.Series(checks)
