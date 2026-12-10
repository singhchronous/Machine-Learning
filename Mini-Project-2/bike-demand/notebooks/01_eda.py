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
# # 01 · Exploratory Data Analysis — UCI Bike Sharing (hourly)
# **Team ItWorksLocally · Problem 4.6 Urban Bike-Sharing Demand Prediction**
#
# Dataset: Capital Bikeshare (Washington DC) hourly rentals 2011–2012, with weather and calendar
# attributes (Fanaee-T & Gama, 2013; UCI ML Repository id 275, CC BY 4.0).
# Target: `cnt` = total rentals in the hour.

# %%
import sys, pathlib
ROOT = pathlib.Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src import plotstyle as ps
from src.features import load_raw, add_features, SEASON_NAMES, WEATHER_NAMES

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
pd.set_option("display.width", 140)

df = load_raw(ROOT / "data" / "hour.csv")
print(df.shape)
df.head()

# %% [markdown]
# ## 1. Structure, types, missing values, duplicates

# %%
info = pd.DataFrame({"dtype": df.dtypes.astype(str), "n_unique": df.nunique(),
                     "n_missing": df.isna().sum()})
print("duplicate rows:", df.duplicated().sum())
print("casual + registered == cnt for every row:", (df.casual + df.registered == df.cnt).all())
info

# %%
df.describe().T.round(3)

# %% [markdown]
# ### Missing *hours* (implicit missing values)
# There are no NaNs, but a full 2-year hourly calendar has 17,544 hours and the file has 17,379.

# %%
full = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
missing = full.difference(df["datetime"])
print("missing hours:", len(missing))
mh = pd.Series(missing)
print("\nby hour of day:\n", mh.dt.hour.value_counts().sort_index().to_dict())
print("\ndays with most missing hours:\n", mh.dt.date.value_counts().head(6))
print("\nmin cnt in file:", df.cnt.min())

# %% [markdown]
# **Observations.** No NaNs and no duplicate rows. `casual + registered == cnt` exactly, so both are
# target components and would leak the answer: they are dropped. `instant` is a row id and is dropped.
# 165 of 17,544 calendar hours are absent. They cluster at 2–5 a.m. (hours with zero rentals were not
# recorded: the minimum `cnt` is 1) and on a few storm days — 29–30 Oct 2012 is **Hurricane Sandy**,
# when the system was shut. Missing hours are **not imputed** for the no-lag models (each row is an
# independent hour), but they matter for lag features (handled by re-indexing to a full hourly calendar).

# %% [markdown]
# ## 2. Target distribution

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(df.cnt, bins=60, color=ps.C[0], edgecolor="white", linewidth=0.5)
ax[0].set(title="cnt (raw)", xlabel="rentals per hour", ylabel="hours")
ax[1].hist(np.log1p(df.cnt), bins=60, color=ps.C[0], edgecolor="white", linewidth=0.5)
ax[1].set(title="log(1 + cnt)", xlabel="log rentals", ylabel="hours")
fig.savefig(FIG / "eda_target_dist.png")
plt.show()
print("skewness raw: %.2f  log1p: %.2f" % (df.cnt.skew(), np.log1p(df.cnt).skew()))
print(df.cnt.quantile([.25, .5, .75, .9, .99]).to_dict())

# %% [markdown]
# **Observations.** `cnt` is right-skewed (skew ≈ 1.28; median 142 vs mean 189) with a long tail up to 977.
# A log(1+cnt) transform removes most of the right skew. This motivates (i) training linear models on
# log(1+cnt) so errors are multiplicative and predictions cannot go negative, and (ii) using RMSE *and*
# MAE, since RMSE is dominated by peak hours.

# %% [markdown]
# ## 3. Time structure: daily pattern, growth trend, seasonality

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
for wd, lab, c in [(1, "Working day", ps.C[0]), (0, "Weekend / holiday", ps.C[1])]:
    g = df[df.workingday == wd].groupby("hr").cnt
    m, q1, q3 = g.mean(), g.quantile(.25), g.quantile(.75)
    ax.plot(m.index, m.values, color=c, label=lab)
    ax.fill_between(m.index, q1, q3, color=c, alpha=.15, linewidth=0)
ax.set(title="Mean rentals by hour (band = interquartile range)", xlabel="hour of day",
       ylabel="rentals per hour", xticks=range(0, 24, 2))
ax.legend()
fig.savefig(FIG / "eda_hourly_profile.png")
plt.show()

# %%
daily = df.groupby("dteday").cnt.sum()
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(daily.index, daily.values, color="#bbbbbb", linewidth=0.8, label="daily total")
ax.plot(daily.index, daily.rolling(30, center=True).mean(), color=ps.C[0], label="30-day mean")
ax.set(title="Daily rentals 2011–2012: strong growth + annual seasonality", ylabel="rentals per day")
ax.legend(loc="upper left")
fig.savefig(FIG / "eda_daily_trend.png")
plt.show()
yr_mean = df.groupby("yr").cnt.mean()
print("mean hourly cnt 2011: %.1f, 2012: %.1f, growth %.0f%%" % (yr_mean[0], yr_mean[1], 100 * (yr_mean[1] / yr_mean[0] - 1)))

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
m = df.groupby(["mnth", "yr"]).cnt.mean().unstack()
ax[0].plot(m.index, m[0], marker="o", ms=4, label="2011")
ax[0].plot(m.index, m[1], marker="o", ms=4, label="2012")
ax[0].set(title="Mean hourly rentals by month", xlabel="month", ylabel="rentals per hour", xticks=range(1, 13))
ax[0].legend()
s = df.groupby("season").cnt.mean().rename(SEASON_NAMES)
ax[1].bar(s.index, s.values, color=ps.C[0], width=.6)
ax[1].set(title="Mean hourly rentals by season", ylabel="rentals per hour")
fig.savefig(FIG / "eda_month_season.png")
plt.show()

# %% [markdown]
# **Observations.**
# * Two completely different daily patterns: working days are **bimodal** (08:00 and 17–18:00 commuting
#   peaks), weekends/holidays are **unimodal** around midday. Hour alone is therefore not enough: the
#   model needs the **hour × working-day interaction** (feature `wd_hr`). This is the single most
#   important non-linear effect in the data.
# * Demand grew **63%** from 2011 to 2012 (mean 144 → 235 rentals/hour). The process is
#   **non-stationary**: a random train/test split would let the model see 2012 hours from the same week as
#   the hours it is tested on. We therefore use **chronological** validation.
# * Clear annual seasonality: lowest in winter (Jan–Feb), highest June–September.

# %% [markdown]
# **Season coding check.** The UCI readme labels season 1 "spring", but in the data season 1 runs
# 21 Dec – 20 Mar (i.e. winter), 2 = spring, 3 = summer, 4 = fall:

# %%
d = pd.read_csv(ROOT / "data" / "day.csv", parse_dates=["dteday"])
d.loc[d.season.diff() != 0, ["dteday", "season"]].head(6)

# %% [markdown]
# ## 4. Weather effects (non-linear)

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
dd = df.assign(temp_c=df.temp * 41, hum_pct=df.hum * 100, wind=df.windspeed * 67)
for a, col, lab in [(ax[0], "temp_c", "temperature (°C)"), (ax[1], "hum_pct", "humidity (%)"), (ax[2], "wind", "wind speed (km/h)")]:
    bins = pd.cut(dd[col], 20)
    g = dd.groupby(bins, observed=True).cnt.agg(["mean", "size"])
    centers = [iv.mid for iv in g.index]
    a.scatter(centers, g["mean"], s=np.clip(g["size"] / 15, 8, 80), color=ps.C[0])
    a.plot(centers, g["mean"], color=ps.C[0], linewidth=1)
    a.set(xlabel=lab, ylabel="mean rentals per hour")
ax[0].set_title("Temperature: rises, then flattens/falls > 33°C")
ax[1].set_title("Humidity: steady decline")
ax[2].set_title("Wind: weak, non-monotonic")
fig.savefig(FIG / "eda_weather_effects.png")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
data = [df[df.weathersit == k].cnt for k in (1, 2, 3, 4)]
ax.boxplot(data, widths=.5, showfliers=False, patch_artist=True,
           boxprops=dict(facecolor="#d6e6f9", edgecolor=ps.C[0]), medianprops=dict(color=ps.C[0], linewidth=2))
ax.set_xticks([1, 2, 3, 4], [f"{k}: {WEATHER_NAMES[k]}\n(n={len(x)})" for k, x in zip((1, 2, 3, 4), data)], fontsize=8)
ax.set(title="Rentals by weather situation", ylabel="rentals per hour")
fig.savefig(FIG / "eda_weathersit.png")
plt.show()
print(df.groupby("weathersit").cnt.agg(["count", "mean", "median"]).round(1))

# %% [markdown]
# **Observations.** Temperature has an inverted-U relation with demand: rentals rise steadily up to
# ~30–33 °C then fall in the hottest hours (> 35 °C). Above ~20% humidity, demand falls steadily as humidity
# rises (the few very-low readings include the 10 Mar 2011 sensor fault). Wind is weak and non-monotonic.
# Windier hours tend to be daytime hours, so the raw wind relation is confounded with hour. Rain/snow (`weathersit` 3) cuts median demand from 159 to 63. Code 4 (heavy rain/storm) has only
# **3 hours** in two years — too rare to learn — so it is merged into code 3. These shapes are non-linear,
# which favours trees/boosting or explicit non-linear terms for linear models.

# %% [markdown]
# ## 5. Correlations and multicollinearity

# %%
num = ["temp", "atemp", "hum", "windspeed", "hr", "mnth", "season", "yr", "workingday", "weathersit", "casual", "registered", "cnt"]
corr = df[num].corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(num)), num, rotation=60, ha="right"); ax.set_yticks(range(len(num)), num)
ax.grid(False)
for i in range(len(num)):
    for j in range(len(num)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(corr.iloc[i, j]) > .6 else ps.TEXT)
fig.colorbar(im, ax=ax, shrink=.8)
ax.set_title("Pearson correlation")
fig.savefig(FIG / "eda_corr.png")
plt.show()
print(corr["cnt"].drop("cnt").sort_values(ascending=False).round(3))

# %%
from statsmodels.stats.outliers_influence import variance_inflation_factor
Xv = df[["temp", "atemp", "hum", "windspeed"]].assign(const=1)
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(4)], index=Xv.columns[:4])
print("VIF:\n", vif.round(1))

# %% [markdown]
# **Observations.** Among legitimate features the strongest linear correlations with `cnt` are temp (0.40),
# hr (0.39) and humidity (−0.32). Pearson r understates `hr` badly because its effect is two-peaked, not
# linear. temp and atemp are almost the same variable (r ≈ 0.99, **VIF ≈ 44**): this inflates OLS
# coefficient variance and makes individual coefficients uninterpretable, which Ridge/Lasso handle.
# season and mnth are also redundant with each other.

# %% [markdown]
# ## 6. Casual vs registered users (why they are excluded as features)

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
for col, c in [("registered", ps.C[0]), ("casual", ps.C[1])]:
    for wd, ls in [(1, "-"), (0, "--")]:
        g = df[df.workingday == wd].groupby("hr")[col].mean()
        ax.plot(g.index, g.values, color=c, linestyle=ls, label=f"{col} · {'working' if wd else 'non-working'} day")
ax.set(title="Registered users commute; casual users ride at weekend midday", xlabel="hour", ylabel="mean rentals", xticks=range(0, 24, 2))
ax.legend(fontsize=8)
fig.savefig(FIG / "eda_casual_registered.png")
plt.show()
print("share of casual rentals: %.1f%%" % (100 * df.casual.sum() / df.cnt.sum()))

# %% [markdown]
# **Observations.** Casual riders (19% of rentals) follow the leisure pattern; registered riders drive the
# commuting peaks. Both are excluded from the features (leakage), but this explains *why* `workingday × hr`
# matters.

# %% [markdown]
# ## 7. Outliers and unusual observations

# %%
q1, q3 = df.groupby(["hr", "workingday"]).cnt.transform(lambda s: s.quantile(.25)), df.groupby(["hr", "workingday"]).cnt.transform(lambda s: s.quantile(.75))
iqr = q3 - q1
out_mask = (df.cnt > q3 + 1.5 * iqr) | (df.cnt < q1 - 1.5 * iqr)
print("global IQR outliers (cnt > Q3+1.5IQR):", (df.cnt > df.cnt.quantile(.75) + 1.5 * (df.cnt.quantile(.75) - df.cnt.quantile(.25))).sum())
print("conditional outliers (within hour x workingday group):", out_mask.sum(), f"({100 * out_mask.mean():.1f}%)")
print("\nwindspeed exactly 0:", (df.windspeed == 0).sum(), f"({100 * (df.windspeed == 0).mean():.1f}%)")
print("humidity exactly 0:", (df.hum == 0).sum(), df.loc[df.hum == 0, "dteday"].dt.date.unique())
low_days = daily.nsmallest(5)
print("\nlowest-demand days:\n", low_days)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].hist(df.windspeed * 67, bins=40, color=ps.C[0], edgecolor="white", linewidth=0.5)
ax[0].set(title="Wind speed: spike at exactly 0", xlabel="km/h", ylabel="hours")
ax[1].hist(df.hum * 100, bins=40, color=ps.C[0], edgecolor="white", linewidth=0.5)
ax[1].set(title="Humidity", xlabel="%", ylabel="hours")
fig.savefig(FIG / "eda_wind_hum.png")
plt.show()

# %% [markdown]
# **Observations.** A global IQR rule flags 505 hours, but almost all are ordinary rush-hour peaks.
# Judged *within* their hour × working-day group only 130 hours (0.7%) are unusual. These are real
# events (storms, holidays), not errors, so they are **kept**; we use robust tree models and report MAE
# alongside RMSE instead of deleting data. Two data-quality issues:
# * 12.5% of `windspeed` values are exactly 0 (no values between 0 and ~6 km/h): almost certainly missing
#   readings coded as 0. We add a `wind_zero` indicator so models can treat them separately.
# * Humidity is 0 for the whole of 10 Mar 2011 (22 hours), which is physically impossible. This is a
#   sensor fault. It affects only 22 rows and is left as is.
# * Lowest day: 29 Oct 2012 (Hurricane Sandy, 22 rentals). It falls inside our **test period**, so test
#   error will include a shock no model can predict from weather codes alone.

# %% [markdown]
# ## 8. Unsupervised structure (PCA, K-Means, GMM)
# **(a) Day-type discovery.** Each day is described by its 24-hour demand *shape* (hourly counts divided
# by the day total). We cluster these profiles without telling the algorithm which days are working days.
# This is analysis only — it uses the target, so it is **not** used as a model feature.

# %%
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

prof = df.pivot_table(index="dteday", columns="hr", values="cnt", aggfunc="sum").fillna(0)
prof = prof[prof.sum(axis=1) > 200]
shape = prof.div(prof.sum(axis=1), axis=0)
wd_day = df.groupby("dteday").workingday.first().loc[shape.index]

pca = PCA(n_components=5).fit(shape)
print("explained variance ratio:", pca.explained_variance_ratio_.round(3))
Z = pca.transform(shape)
km = KMeans(n_clusters=2, n_init=20, random_state=0).fit(shape)
gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=0).fit(Z[:, :3])
ct = pd.crosstab(km.labels_, wd_day.map({1: "working", 0: "non-working"}))
print("\nK-Means clusters vs actual day type:\n", ct)
agree = max((km.labels_ == wd_day.values).mean(), (km.labels_ != wd_day.values).mean())
print(f"K-Means agreement with workingday flag: {100 * agree:.1f}%")
g_lab = gmm.predict(Z[:, :3])
g_agree = max((g_lab == wd_day.values).mean(), (g_lab != wd_day.values).mean())
print(f"GMM (3 PCs) agreement with workingday flag: {100 * g_agree:.1f}%")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for wd, lab, c in [(1, "working day", ps.C[0]), (0, "non-working day", ps.C[1])]:
    m = wd_day.values == wd
    ax[0].scatter(Z[m, 0], Z[m, 1], s=10, alpha=.7, color=c, label=lab, edgecolor="white", linewidth=.3)
ax[0].set(title="PCA of daily demand shapes", xlabel=f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% var)",
          ylabel=f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}% var)")
ax[0].legend()
# name each cluster by its majority day type so colours match the left panel
for k in range(2):
    is_work = wd_day.values[km.labels_ == k].mean() > .5
    name = "commute-shape" if is_work else "leisure-shape"
    ax[1].plot(range(24), km.cluster_centers_[k], color=ps.C[0] if is_work else ps.C[1],
               label=f"{name} cluster (n={(km.labels_ == k).sum()})")
ax[1].set(title="Cluster centroids: commute vs leisure shape", xlabel="hour", ylabel="share of day's rentals", xticks=range(0, 24, 2))
ax[1].legend(fontsize=8)
fig.savefig(FIG / "eda_unsupervised_days.png")
plt.show()
mis = shape.index[(km.labels_ == km.labels_[0]) != (wd_day.values == wd_day.values[0])]
print("days where cluster disagrees with flag (first 15):", [str(x.date()) for x in mis[:15]])

# %% [markdown]
# **(b) Weather regimes.** K-Means on the four standardised weather variables gives interpretable weather
# regimes; these are re-used in the modelling notebook to check whether error changes across weather conditions.
# **(c) PCA on weather inputs** shows how redundant they are (temp/atemp).

# %%
from sklearn.preprocessing import StandardScaler
W = df[["temp", "atemp", "hum", "windspeed"]]
Ws = StandardScaler().fit_transform(W)
pw = PCA().fit(Ws)
print("weather PCA explained variance:", pw.explained_variance_ratio_.round(3))
inertia = {k: KMeans(n_clusters=k, n_init=10, random_state=0).fit(Ws).inertia_ for k in range(2, 9)}
print("K-Means inertia by k:", {k: round(v) for k, v in inertia.items()})
bic = {k: GaussianMixture(n_components=k, random_state=0).fit(Ws).bic(Ws) for k in range(2, 9)}
print("GMM BIC by k:", {k: round(v) for k, v in bic.items()})
km4 = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Ws)
reg = df.assign(regime=km4.labels_).groupby("regime").agg(
    temp_c=("temp", lambda s: 41 * s.mean()), hum_pct=("hum", lambda s: 100 * s.mean()),
    wind_kmh=("windspeed", lambda s: 67 * s.mean()), mean_cnt=("cnt", "mean"), hours=("cnt", "size"))
reg.round(1)

# %% [markdown]
# **Observations (unsupervised).**
# * On daily demand *shapes*, PC1 alone explains **71%** of the variance and separates the commute shape
#   from the leisure shape. K-Means (k=2) recovers the working-day flag for **98.2%** of days, and a GMM
#   on 3 PCs for **98.8%**, without ever seeing the flag. This confirms that `workingday` (and its
#   interaction with hour) is the key structural feature.
# * The days where the clusters disagree with the official flag are informative: the Friday after
#   Thanksgiving and the days between Christmas and New Year are "working days" that *behave* like
#   holidays. DC Emancipation Day (15 Apr 2011, 16 Apr 2012) is flagged as a holiday but *behaves* like a
#   working day. This shows a limitation of the calendar feature.
# * On the 4 weather variables, the last PC has 0.3% variance (the temp/atemp redundancy). The GMM BIC
#   drops sharply at k=4. We keep a 4-regime K-Means segmentation (hot-dry, mild-dry-windy, warm-humid,
#   cool-humid) for **per-regime error analysis**. PCA as a *preprocessing step* for the supervised models
#   is tested in notebook 02.
