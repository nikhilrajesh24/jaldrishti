# JalDrishti — Predictive Water Intelligence for India

JalDrishti is an academic prototype for reservoir observation, forecasting and water-risk exploration. It uses official Central Water Commission (CWC) data distributed through the National Water Data Portal (NWDP), compares statistical, machine-learning and deep-learning models, and displays short-range weather context.

## Forecasting models

The Forecast Lab contains six models in three families:

| Family | Model | Plain-language description |
|---|---|---|
| Statistical | Holt damped trend | Estimates the current level and trend, gradually reducing the trend's influence further into the forecast. |
| Statistical | SARIMA | Models time-series dependence and seasonal behaviour. Annual seasonality is activated only when at least two years of daily observations are available; shorter series use a non-seasonal ARIMA specification. |
| Machine learning | Random Forest | Combines decision trees trained on lagged values, rolling statistics and calendar features. |
| Machine learning | XGBoost | Builds decision trees sequentially, with each new tree correcting errors made by earlier trees. |
| Deep learning | LSTM | A recurrent neural network that learns sequential patterns from the previous 21 daily observations and predicts the next-day change. |
| Deep learning | GRU | A more compact recurrent neural network, using a gated memory mechanism to learn sequential patterns. |

All models are evaluated using expanding-window rolling-origin backtesting and MAE, RMSE and sMAPE. LSTM and GRU are experimental when only short historical records are available.

## Data sources and refresh behaviour

- **Reservoir observations:** CWC CSV resources distributed through NWDP. The app attempts to download the published 2026–2030 CWC Odisha storage and Madhya Pradesh water-level resources at runtime. Successful downloads are merged with the bundled historical CSVs. The live download is cached for six hours; the sidebar button forces a refresh.
- **Fallback:** If an official CSV cannot be reached, the app continues using the bundled historical CSVs and reports the source failure in the refresh-status table.
- **Weather:** Open-Meteo forecast API, used for contextual weather outlooks. Weather is not yet an input to the reservoir forecasting models because date-aligned historical weather observations have not yet been assembled.

The NWDP page identifies the CWC dataset as CSV/API data and lists the newer resource files. The CWC national Reservoir Storage Monitoring System (RSMS) publishes a weekly bulletin; this app must not be described as minute-by-minute national telemetry. The current NWDP resources used by this prototype are limited to the listed state datasets and do not constitute full national reservoir coverage.

Sources:
- https://nwdp.nwic.gov.in/en/dataset/reservoir-water-level-manual-daily-centre-water-commission_cwc
- https://rsms.cwc.gov.in/frameWork/web/public-dashboard
- https://open-meteo.com/en/docs

## Important measurement distinction

- Reservoir storage is measured in million cubic metres (MCM).
- Reservoir water level is measured in metres.
- The app does not convert water level into storage. Such conversion requires the reservoir-specific elevation–storage curve.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free on Streamlit Community Cloud

1. Push the contents of this folder to the root of a public GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select the repository, branch `main`, and main file `app.py`.
4. Deploy. Streamlit Community Cloud will provide a public `*.streamlit.app` URL.

## Limitations to disclose

- The current source coverage is limited to the CWC resources listed above and the bundled historical samples; it is not yet an India-wide reservoir panel.
- CWC's national RSMS bulletin is weekly. NWDP resource refresh timing and the date of the latest actual observation are not necessarily the same.
- A short daily series cannot reliably learn multi-year monsoon seasonality. Annual SARIMA seasonality is therefore enabled only when enough history exists.
- Deep-learning forecasts are exploratory until several years of quality-controlled daily observations are available.
- Weather is contextual only; it is not yet a predictor in the models.
- The app is an academic prototype, not an official CWC product or operational water-release advisory system.
