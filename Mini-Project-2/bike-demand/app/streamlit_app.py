"""Streamlit app · Urban Bike-Sharing Demand Prediction (Team ItWorksLocally, Problem 4.6).

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import (FEATURES, SEASON_NAMES, WEATHER_NAMES, add_features,  # noqa: E402
                          build_input_row, season_from_date)

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8c8c8c"
st.set_page_config(page_title="Bike-Sharing Demand Predictor", page_icon="🚲", layout="wide")


# ------------------------------------------------------------------ loaders
@st.cache_resource
def load_models():
    final = joblib.load(ROOT / "models" / "final_model.joblib")
    linear = joblib.load(ROOT / "models" / "linear_model.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    return final, linear, meta


@st.cache_data
def load_results():
    r = ROOT / "results"
    return {name: pd.read_csv(r / f"{name}.csv") for name in
            ["cv_results", "test_results", "feature_importance", "segment_performance", "test_predictions"]}


def is_holiday(d: dt.date) -> bool:
    """US federal holidays (observed) + DC Emancipation Day, as in the training data."""
    hol = USFederalHolidayCalendar().holidays(f"{d.year}-01-01", f"{d.year}-12-31")
    emancipation = pd.Timestamp(d.year, 4, 16)
    if emancipation.dayofweek == 5:
        emancipation -= pd.Timedelta(days=1)
    elif emancipation.dayofweek == 6:
        emancipation += pd.Timedelta(days=1)
    return pd.Timestamp(d) in hol or pd.Timestamp(d) == emancipation


def predict(model, frame: pd.DataFrame) -> np.ndarray:
    X = add_features(frame)[FEATURES]
    return np.clip(model.predict(X), 0, None)


def interval(meta, p):
    for b in meta["residual_interval_by_prediction"]:
        if b["lo"] < p <= b["hi"]:
            return max(0, p + b["q10"]), p + b["q90"]
    return None


try:
    final_model, linear_model, meta = load_models()
    R = load_results()
except FileNotFoundError as e:
    st.error(f"Model files not found ({e.filename}). Run `notebooks/02_modeling.ipynb` first (see README).")
    st.stop()

# ------------------------------------------------------------------ header
st.title("🚲 Urban Bike-Sharing Demand Predictor")
st.caption("Predicts the number of bikes rented in one hour from the calendar and the weather. "
           "Trained on Capital Bikeshare (Washington DC) hourly data, 2011–2012 · Team ItWorksLocally · AIT511 Project 4.6")

with st.sidebar:
    st.header("Model card")
    st.markdown(f"**Model:** {meta['family']}  \n{meta['description']}")
    st.markdown(f"**Hyperparameters:** `{meta['best_params']}`")
    c1, c2 = st.columns(2)
    c1.metric("CV RMSE", f"{meta['cv']['RMSE']:.1f}")
    c2.metric("Test RMSE", f"{meta['test']['RMSE']:.1f}")
    c1.metric("Test MAE", f"{meta['test']['MAE']:.1f}")
    c2.metric("Test R²", f"{meta['test']['R2']:.3f}")
    st.caption("CV = walk-forward validation, Apr–Sep 2012. Test = held-out Oct–Dec 2012. "
               f"The deployed model is refitted on {meta['deployment_training_data']}.")
    st.divider()
    st.caption("Educational project. Not an operational forecasting system.")

tab_pred, tab_cmp, tab_ins, tab_batch, tab_about = st.tabs(
    ["🔮 Predict", "📊 Model comparison", "🔍 Errors & feature importance", "📄 Batch prediction", "ℹ️ About & limitations"])

# ================================================================== PREDICT
with tab_pred:
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Inputs")
        date = st.date_input("Date", dt.date(2012, 6, 13), min_value=dt.date(2011, 1, 1), max_value=dt.date(2013, 12, 31))
        hour = st.slider("Hour of day (start of hour)", 0, 23, 17, format="%d:00")
        auto_hol = is_holiday(date)
        holiday = st.checkbox("Public holiday", value=auto_hol,
                              help="Auto-filled from the US federal calendar + DC Emancipation Day. You can override it.")
        weathersit = st.selectbox("Weather situation", [1, 2, 3], format_func=lambda k: WEATHER_NAMES[k] if k < 3 else "Rain, snow or storm")
        temp_c = st.slider("Temperature (°C)", -8.0, 39.0, 28.0, 0.5)
        own_feel = st.toggle("Set 'feels-like' temperature separately", value=False)
        feels_c = st.slider("Feels-like temperature (°C)", -16.0, 50.0, temp_c, 0.5) if own_feel else temp_c
        hum = st.slider("Humidity (%)", 0, 100, 60)
        wind = st.slider("Wind speed (km/h)", 0.0, 57.0, 13.0, 0.5)

        row = build_input_row(pd.Timestamp(date), hour, temp_c, feels_c, hum, wind, weathersit, holiday)
        r0 = row.iloc[0]
        st.caption(f"Derived features → **{pd.Timestamp(date):%A}**, "
                   f"{'working day' if r0.workingday else 'non-working day'}, season: **{SEASON_NAMES[r0.season]}**, "
                   f"year level: {'2012' if r0.yr else '2011'}")
        if pd.Timestamp(date).year > 2012:
            st.warning("Dates after 2012 are outside the training data. The model uses the 2012 demand level "
                       "and cannot know about later growth or system changes.")

    with right:
        st.subheader("Prediction")
        p = float(predict(final_model, row)[0])
        p_lin = float(predict(linear_model, row)[0])
        iv = interval(meta, p)
        m1, m2 = st.columns(2)
        m1.metric(f"Predicted rentals, {hour:02d}:00–{hour:02d}:59", f"{p:,.0f} bikes")
        m2.metric("Linear model (Ridge) for comparison", f"{p_lin:,.0f} bikes", delta=f"{p_lin - p:+,.0f} vs final",
                  delta_color="off")
        if iv:
            st.caption(f"Typical range: **{iv[0]:,.0f} – {iv[1]:,.0f}** bikes. This is the 10th–90th percentile of test-set "
                       "errors for predictions of this size, not a formal prediction interval.")

        # 24-hour profile for the same day & weather
        day = pd.concat([build_input_row(pd.Timestamp(date), h, temp_c, feels_c, hum, wind, weathersit, holiday)
                         for h in range(24)], ignore_index=True)
        prof = pd.DataFrame({"hour": range(24), "rentals": predict(final_model, day)})
        base = alt.Chart(prof).mark_line(color=BLUE, strokeWidth=2.5).encode(
            x=alt.X("hour:Q", scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(tickCount=12, title="hour of day")),
            y=alt.Y("rentals:Q", title="predicted rentals"),
            tooltip=[alt.Tooltip("hour:Q"), alt.Tooltip("rentals:Q", format=",.0f")])
        dot = alt.Chart(prof[prof.hour == hour]).mark_point(color=ORANGE, size=140, filled=True).encode(x="hour:Q", y="rentals:Q")
        st.markdown("**Whole-day profile with the same weather**")
        st.altair_chart((base + base.mark_point(color=BLUE, size=30, filled=True) + dot).properties(height=260), width="stretch")

        # what-if: temperature sweep at the chosen hour
        temps = np.arange(-6, 39.5, 1.0)
        sweep = pd.concat([build_input_row(pd.Timestamp(date), hour, t, t, hum, wind, weathersit, holiday) for t in temps], ignore_index=True)
        sw = pd.DataFrame({"temperature (°C)": temps, "Final model": predict(final_model, sweep),
                           "Linear (Ridge)": predict(linear_model, sweep)}).melt("temperature (°C)", var_name="model", value_name="rentals")
        st.markdown(f"**What if the temperature were different?** (hour {hour:02d}:00, other inputs fixed)")
        ch = alt.Chart(sw).mark_line(strokeWidth=2).encode(
            x="temperature (°C):Q", y=alt.Y("rentals:Q", title="predicted rentals"),
            color=alt.Color("model:N", scale=alt.Scale(domain=["Final model", "Linear (Ridge)"], range=[BLUE, GREY]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["model", "temperature (°C)", alt.Tooltip("rentals:Q", format=",.0f")])
        rule = alt.Chart(pd.DataFrame({"temperature (°C)": [temp_c]})).mark_rule(color=ORANGE, strokeDash=[4, 3]).encode(x="temperature (°C):Q")
        st.altair_chart((ch + rule).properties(height=230), width="stretch")

# ================================================================== COMPARISON
with tab_cmp:
    cv = R["cv_results"].sort_values("cv_rmse")
    st.subheader("All models · walk-forward cross-validation (6 monthly folds, Apr–Sep 2012)")
    st.caption("Every model was tuned and scored with the same chronological folds. Lower RMSE is better. "
               "X1 uses lagged demand (a different, nowcasting setting) and is shown for reference only.")
    chart_df = cv.assign(label=cv["id"] + " · " + cv["family"],
                         selected=np.where(cv["id"] == meta["model_id"], "selected", "other"))
    bars = alt.Chart(chart_df).mark_bar(cornerRadiusEnd=3, height=14).encode(
        y=alt.Y("label:N", sort=alt.EncodingSortField("cv_rmse", order="ascending"), title=None),
        x=alt.X("cv_rmse:Q", title="CV RMSE (rentals per hour)"),
        color=alt.Color("selected:N", scale=alt.Scale(domain=["selected", "other"], range=[BLUE, "#c4c4c4"]), legend=None),
        tooltip=["id", "family", "description", "best_params", alt.Tooltip("cv_rmse:Q", format=".1f"),
                 alt.Tooltip("cv_mae:Q", format=".1f"), alt.Tooltip("cv_r2:Q", format=".3f")])
    st.altair_chart(bars.properties(height=26 * len(cv)), width="stretch")
    st.dataframe(cv.rename(columns={"cv_rmse": "CV RMSE", "cv_rmse_sd": "RMSE SD (folds)", "cv_mae": "CV MAE",
                                    "cv_r2": "CV R²", "n_configs": "# configs", "fit_seconds": "tuning time (s)"}),
                 hide_index=True, width="stretch")
    st.subheader("Held-out test set (Oct–Dec 2012)")
    st.caption("Reported once after model selection; never used to choose models. 'excl. Sandy' removes 29–30 Oct 2012 (Hurricane Sandy).")
    st.dataframe(R["test_results"].rename(columns={"RMSE_excl_Sandy": "RMSE excl. Sandy", "cv_rmse": "CV RMSE"}),
                 hide_index=True, width="stretch")
    st.image(str(ROOT / "figures" / "model_validation_scheme.png"), caption="Validation scheme")

# ================================================================== INSIGHTS
with tab_ins:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Feature importance")
        fi = R["feature_importance"].head(14)
        st.altair_chart(alt.Chart(fi).mark_bar(color=BLUE, cornerRadiusEnd=3, height=14).encode(
            y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("importance:Q", title="RMSE increase when shuffled (test set)"),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".1f"), alt.Tooltip("sd:Q", format=".1f")]
        ).properties(height=380), width="stretch")
        st.caption("Permutation importance on the test set. Time of day (hr, its cyclic terms and the working-day×hour "
                   "interaction) dominates, followed by temperature, the seasonal day-of-year term and humidity. Correlated "
                   "features share importance. `yr` scores ~0 only because it is constant (2012) in the test period.")
    with c2:
        st.subheader("Error by segment")
        sp = R["segment_performance"]
        seg_name = st.selectbox("Split errors by", sp["segment"].unique(),
                                format_func=lambda s: {"season_name": "Season", "weather": "Weather situation", "regime": "Weather regime (K-Means)",
                                                       "day_type": "Day type", "daypart": "Time of day", "period": "Period"}.get(s, s))
        t = sp[sp.segment == seg_name].drop(columns="segment")
        order = ["Spring", "Summer", "Fall", "Winter", "night", "morning_peak", "midday", "evening_peak", "late_evening"]
        t = t.assign(_o=t.level.map({k: i for i, k in enumerate(order)}).fillna(99)).sort_values(["_o", "level"]).drop(columns="_o")
        st.altair_chart(alt.Chart(t).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
            x=alt.X("level:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("rel_MAE_%:Q", title="MAE as % of mean demand"),
            tooltip=list(t.columns)).properties(height=250), width="stretch")
        st.dataframe(t, hide_index=True, width="stretch")
        st.caption("Absolute errors grow with demand, so relative MAE is the fairer comparison across segments.")

    st.subheader("Actual vs predicted on the held-out test period")
    tp = R["test_predictions"].assign(datetime=lambda d: pd.to_datetime(d.datetime))
    # re-index to every hour so hours missing from the data show as gaps, not straight lines
    tp = tp.set_index("datetime").reindex(pd.date_range(tp.datetime.min(), tp.datetime.max(), freq="h")).rename_axis("datetime").reset_index()
    rng = st.slider("Date range", tp.datetime.min().date(), tp.datetime.max().date(),
                    (dt.date(2012, 10, 22), dt.date(2012, 11, 4)))
    w = tp[(tp.datetime.dt.date >= rng[0]) & (tp.datetime.dt.date <= rng[1])].melt("datetime", var_name="series", value_name="rentals")
    st.altair_chart(alt.Chart(w).mark_line(strokeWidth=1.6).encode(
        x=alt.X("datetime:T", title=None), y=alt.Y("rentals:Q"),
        color=alt.Color("series:N", scale=alt.Scale(domain=["actual", "predicted"], range=[GREY, BLUE]), legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("datetime:T", format="%a %d %b %H:00"), "series", alt.Tooltip("rentals:Q", format=",.0f")]
    ).properties(height=280).interactive(bind_y=False), width="stretch")
    st.image(str(ROOT / "figures" / "residuals.png"), caption="Residual diagnostics (test set)")

# ================================================================== BATCH
with tab_batch:
    st.subheader("Predict many hours at once")
    st.markdown("Upload a CSV with the UCI hourly columns: `dteday, hr, season, yr, mnth, holiday, weekday, workingday, "
                "weathersit, temp, atemp, hum, windspeed` (normalised as in the dataset). Extra columns are ignored.")
    st.caption("Example file: `data/sample_batch.csv` (1–7 Dec 2012, includes the true `cnt` so the app also reports the error).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            b = pd.read_csv(up, parse_dates=["dteday"])
            b["predicted_cnt"] = predict(final_model, b).round(0)
            st.dataframe(b.head(200), width="stretch")
            if "cnt" in b:
                err = b["cnt"] - b["predicted_cnt"]
                st.info(f"Rows: {len(b):,} · RMSE {np.sqrt((err ** 2).mean()):.1f} · MAE {err.abs().mean():.1f}")
            st.download_button("Download predictions", b.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception as e:  # show a readable message instead of a traceback
            st.error(f"Could not score this file: {e}")

# ================================================================== ABOUT
with tab_about:
    st.subheader("Problem")
    st.markdown("""
Bike-sharing operators must move bikes between stations ("rebalancing") and plan staff and maintenance. That needs
an estimate of **how many bikes will be rented in a given hour**. This app predicts the hourly system-wide rental count
`cnt` from the calendar (date, hour, working day, holiday, season) and the weather (situation, temperature, feels-like
temperature, humidity, wind).

**Data:** UCI Bike Sharing Dataset (Fanaee-T & Gama, 2013), Capital Bikeshare, Washington DC, 17,379 hourly records,
1 Jan 2011 – 31 Dec 2012. `casual` and `registered` are excluded because they sum to the target (leakage).

**Validation:** chronological. Models are tuned with walk-forward monthly CV (Apr–Sep 2012) and tested once on Oct–Dec 2012.

**Intended use:** education and demonstration of the ML workflow; what-if exploration of weather and calendar effects
on aggregate demand.
""")
    st.subheader("Limitations")
    st.markdown("""
* **Two years, one city.** Demand grew 63% between 2011 and 2012. The model learns 2012's level and cannot extrapolate
  growth, new stations, pricing changes or other cities.
* **System-wide, not per station.** It cannot tell where bikes are needed.
* **Weather is taken as known.** In real forecasting the weather inputs are forecasts, which adds error not measured here.
* **Unusual events** (hurricanes, closures, large events, transit strikes) are not in the features. Hurricane Sandy
  (29–30 Oct 2012) is badly over-predicted.
* **Holiday definition.** Some days are officially working days but behave like holidays (e.g. the day after
  Thanksgiving, 24–31 Dec); the model follows the official flag.
* **No lag features** in the deployed model. Knowing recent demand improves accuracy (see X1 in the comparison), but
  that needs a live data feed.
* The range shown under a prediction is based on past test errors. It is not a calibrated prediction interval.
""")
