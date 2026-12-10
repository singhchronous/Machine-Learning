# Urban Bike-Sharing Demand Prediction

**AIT511 Machine Learning · Course Project II · Problem 4.6**
**Team ItWorksLocally**

This project predicts how many bikes are rented in one hour across the Capital Bikeshare system (Washington DC), using calendar, seasonal, time-of-day and weather attributes. The model is trained on the UCI Bike Sharing hourly dataset (17,379 hours, 2011–2012), validated chronologically, and demonstrated in a Streamlit app.

| | |
|---|---|
| Target | `cnt`: total rentals in the hour (`casual` and `registered` are excluded because they sum to `cnt`) |
| Validation | walk-forward monthly CV (6 folds, Apr–Sep 2012) for model selection; Oct–Dec 2012 held out as the test set |
| Final model | weighted average of a Ridge model (log target, polynomial weather terms) and HistGradientBoosting (Poisson loss) |
| Report | `report/ItWorksLocally_4.6.pdf` |

## Repository layout

```
data/                 hour.csv, day.csv (UCI, CC BY 4.0) + data/README.md (source, version, checksum)
src/features.py       loading, feature engineering, preprocessing (shared by notebooks and app)
src/modeling.py       experiment definitions, chronological splits, walk-forward CV, metrics
src/plotstyle.py      shared figure style
notebooks/01_eda.ipynb        exploratory analysis + PCA / K-Means / GMM
notebooks/02_modeling.ipynb   all model experiments, evaluation, residuals, segment errors, model export
notebooks/03_overfitting_checks.ipynb   train vs CV vs test for every model, tuning curves, bootstrap, validity checks
notebooks/*.py        the same notebooks as plain-text (jupytext) files, for easy diffing
models/               final_model.joblib (preprocessing + model pipeline), linear_model.joblib, metadata.json
results/              CSV outputs: CV table, test table, segment errors, feature importance, test predictions
figures/              all figures used in the report
app/streamlit_app.py  Streamlit application
report/               final report PDF and app screenshots
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`scikit-learn` is pinned to the version the saved model was trained with. If you change it, re-run notebook 02 to re-create `models/`.

## Run the Streamlit app

From the repository root:

```bash
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501. It has five tabs:

1. **Predict**: inputs for date, hour, weather and holiday; the prediction with a typical error range; a comparison with the linear model; the whole-day profile; and a temperature what-if curve.
2. **Model comparison**: CV results for every model, plus the held-out test results.
3. **Errors & feature importance**: permutation importance, errors by season, weather, time of day and weather regime, and actual vs predicted over the test period.
4. **Batch prediction**: upload a CSV in the UCI schema (example: `data/sample_batch.csv`) and download the predictions.
5. **About & limitations**.

## Reproduce the results

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3000 notebooks/03_overfitting_checks.ipynb
```

Notebooks 02 and 03 take about 10 minutes each on 2 CPU cores. It rewrites `results/`, `figures/` and `models/`. All random seeds are fixed (42).

## Report

The final report is `report/ItWorksLocally_4.6.pdf`. Every number in it comes from the notebook outputs in `results/`.

## Dataset

UCI Bike Sharing Dataset, https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. Fanaee-T, H. & Gama, J. (2013), *Progress in Artificial Intelligence* 2, 113–127. Licensed CC BY 4.0. See `data/README.md` for the exact file version.

## Limitations

The model is trained on one city over two years, predicts system-wide (not per-station) demand, assumes the weather is known, and cannot anticipate unusual events (for example, Hurricane Sandy in Oct 2012). See the report, Section 8.
