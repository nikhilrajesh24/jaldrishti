# JalDrishti — Reservoir Forecasting and Water Intelligence

JalDrishti is an academic forecasting prototype using Central Water Commission (CWC) reservoir observations distributed through the National Water Data Portal (NWDP). It compares statistical, machine-learning and deep-learning methods for two separate targets: reservoir storage and reservoir water level.

## Why the app now uses multiple frequencies

The original app required 180 usable daily storage observations. That excluded most reservoirs because the source data is irregularly reported and because water-level series were not included in the forecasting selector.

The December 7, 2026 data audit found 95 distinct reservoir/metric series across the national NWDP snapshot and two bundled historical CWC files:

| Measurement | Series |
|---|---:|
| Storage | 18 |
| Water level | 77 |
| Total | 95 |

The audit applies each series' actual observations to daily, weekly, monthly and yearly bins. For storage and water-level stock measurements, a lower-frequency bin uses the last genuine observation in that period. It does not sum values or manufacture new readings.

### Forecast-ready series after short-gap handling

| Frequency | Storage | Water level | Total |
|---|---:|---:|---:|
| Daily | 1 | 0 | 1 |
| Weekly | 1 | 0 | 1 |
| Monthly | 14 | 63 | 77 |
| Yearly | 15 | 50 | 65 |

Monthly is the default because it provides the broadest usable coverage. The user can switch to daily, weekly or yearly. The app shows only reservoirs that meet the minimum statistical-history threshold at the selected frequency and exposes a separate list of reservoirs with insufficient history.

These counts are data-readiness results, not a guarantee of model accuracy. A forecast is always dated from the latest actual observation available for the selected reservoir. The app warns when that observation is more than 90 days old.

The detailed audit is stored in `data/frequency_coverage_audit.json` and can be regenerated with:

```bash
python pipeline/audit_reservoir_frequencies.py
```

## Forecasting models

| Family | Models |
|---|---|
| Statistical | Holt damped trend, SARIMA |
| Machine learning | Random Forest, XGBoost |
| Deep learning | LSTM, GRU |

Model minimum history varies by frequency:

| Frequency | Statistical | Machine learning | Deep learning |
|---|---:|---:|---:|
| Daily | 60 | 90 | 180 |
| Weekly | 26 | 52 | 104 |
| Monthly | 18 | 36 | 60 |
| Yearly | 8 | 25 | 40 |

Models that do not meet their minimum are marked not eligible; they are not forced into the comparison. Backtesting uses chronological expanding windows and the same test horizon for models that are eligible.

### Forecast horizons

- Daily: 7, 14 or 30 days
- Weekly: 4, 8 or 12 weeks
- Monthly: 3, 6 or 12 months
- Yearly: 1, 2 or 3 years

Metrics: MAE, RMSE and sMAPE. Lower RMSE is used for the primary ranking, while MAE, sMAPE, test-window completion and data quality remain visible.

## Data sources and refresh behaviour

- **National observations:** the repository's refreshed NWDP national snapshot, with source metadata retained.
- **Historical CWC samples:** the bundled Odisha reservoir-storage and Madhya Pradesh reservoir-water-level files. These are loaded into the same observation panel rather than being ignored.
- **Newer NWDP data:** ingestion is handled by the repository's scheduled national refresh workflow. Only resources with recognised date, station and measurement fields are loaded.
- **CWC national RSMS bulletin:** CWC publishes a separate weekly national bulletin. Its public dashboard/index currently returns HTTP 401 to the GitHub Actions runner, so the current release does not claim to have integrated the national PDF history. This remains a data-ingestion improvement to pursue.

## Important measurement distinction

- Storage is measured in MCM (million cubic metres); BCM is converted to MCM.
- Water level is measured in metres.
- Storage and water level are modelled separately. Water level is never converted to storage without a reservoir-specific elevation-storage curve.
- Weekly/monthly/yearly forecasts are forecasts at those frequencies; aggregation does not create daily observations.
- Missing periods are not forward-filled. Only short internal gaps are interpolated, and the app displays the number interpolated.
- A stale last observation is labelled as stale. A forecast from a 2023 observation is not presented as a current 2026 estimate.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select the repository, branch `main`, and main file `app.py`.
4. Deploy.

## Experimental multivariate extension: rainfall

The branch includes `pipeline/audit_rainfall_multivariate.py` and a dedicated GitHub Actions workflow. The audit downloads CWC rainfall resources distributed through NWDP for Madhya Pradesh and Odisha, then tests whether lagged rainfall adds predictive value for the bundled CWC reservoir series in the overlapping monthly period.

- Rainfall is aggregated from station daily totals to a state-level station-average monthly total. This is a proxy, not catchment-average rainfall.
- The model uses only previous-month rainfall and the previous three months' rainfall total. It does not use rainfall from the month being forecast or any future rainfall.
- A Random Forest with rainfall features is compared with the same Random Forest using target-history and seasonal features only.
- Evaluation is monthly, one-step-ahead, expanding-window backtesting on identical paired observations. A smaller overlapping sample is used rather than pretending rainfall exists across the full reservoir history.
- The rainfall-augmented model is not part of the user-facing app unless the audit demonstrates a defensible improvement. A negative RMSE change indicates improvement.

The workflow is included on the audit branch; its execution and actual paired-series results must be checked before the rainfall model is promoted into the app.

## Limitations

- Reservoir coverage depends on which CWC/NWDP resources can be discovered, downloaded and parsed; this is not a census of every Indian reservoir.
- Some series are old or irregularly reported. The latest observation date must be checked before interpreting a forecast.
- Deep-learning models are available only when the selected series has sufficient observations; their results remain experimental on short series.
- Weather is not currently a model input because historical rainfall has not yet been aligned to reservoir observation dates.
- JalDrishti is an academic prototype, not an official CWC product or an operational dam-release advisory system.
