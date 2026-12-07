# JalDrishti — Professor's Methodology Guide

## 1. Project objective

JalDrishti is a reservoir water-intelligence prototype. Its purpose is to combine reservoir observations, forecasting models and weather context in one application. Instead of only showing how much water a reservoir held in the past, it explores whether historical patterns can help estimate future storage or water levels.

The intended users include water-resource planners, irrigation stakeholders, hydropower operators, water-intensive industries and analysts. The current prototype is a research demonstration, not an operational control system.

## 2. Data used

The application uses Central Water Commission (CWC) reservoir datasets made available through the National Water Data Portal (NWDP). It bundles two historical files and attempts to download the corresponding newer 2026–2030 CSV resources when the application starts.

- Rengali Reservoir, Odisha: reservoir storage, measured in million cubic metres (MCM).
- Bargi Reservoir, Madhya Pradesh: reservoir water level, measured in metres.

The app preserves the distinction between these measurements. Water level cannot be converted into storage without a reservoir-specific elevation–storage relationship.

When a live NWDP download succeeds, the app combines those observations with the bundled historical file and prefers the downloaded value where the same reservoir and date occur in both. The download is cached for six hours, with a manual refresh control. If a download fails, the app falls back to the bundled file and shows the failure in the data-refresh status panel.

The CWC national Reservoir Storage Monitoring System publishes a weekly reservoir bulletin. Therefore, “live” in this prototype means that the app attempts to fetch the latest available official NWDP CSV when opened or manually refreshed; it does not mean continuous or minute-by-minute telemetry. The resources currently wired into the prototype are limited to the Odisha storage and Madhya Pradesh water-level resources, not all reservoirs in India.

## 3. Data preparation

1. Read the CWC CSV file.
2. Identify the observation date, station, state and measurement column.
3. Convert the observation timestamp into a standard date and the measurement into a numeric value.
4. Retain the measurement type and unit so storage and water level are never mixed.
5. Where multiple readings exist on the same date, retain the final valid reading for that day.
6. Combine bundled and refreshed records, preferring the refreshed source for duplicate reservoir/date records.
7. For forecasting, convert the selected storage series to daily frequency and interpolate only short internal gaps (up to three days). Longer gaps are not filled.

## 4. Forecasting models

The Forecast Lab compares six models across three families.

### Statistical models

**Holt damped-trend exponential smoothing** estimates the current underlying storage level and its direction of movement. It gradually reduces the influence of the trend as the forecast extends, avoiding an assumption that the recent rate of change will continue indefinitely.

**SARIMA** stands for Seasonal AutoRegressive Integrated Moving Average. It models relationships between observations, changes over time and seasonal behaviour. A full annual seasonal component is enabled only when at least two years of daily observations are available. With shorter records, the implementation uses a non-seasonal ARIMA specification because one annual cycle is not enough to estimate a reliable repeating annual pattern.

### Machine-learning models

**Random Forest** trains multiple decision trees and averages their outputs. The inputs include recent storage values (lags), rolling averages, rolling variation and calendar features. This lets the model learn non-linear relationships without requiring a fixed linear equation.

**XGBoost** builds decision trees sequentially. Each new tree attempts to correct errors made by the existing ensemble. It uses the same lagged and calendar-based inputs as Random Forest, allowing a more comparable machine-learning evaluation.

### Deep-learning models

**LSTM (Long Short-Term Memory)** is a recurrent neural network designed for sequential data. It processes a 21-day window of previous observations and learns how the sequence relates to the next day's change. Its memory gates help it retain useful information from earlier observations.

**GRU (Gated Recurrent Unit)** is another recurrent neural network. It has a simpler gating structure than LSTM and can learn sequential dependencies with fewer parameters. Comparing both helps test whether the more compact recurrent architecture is sufficient for this dataset.

The LSTM and GRU are deliberately treated as experimental. A short historical record may not contain enough examples for deep learning to generalise, particularly for monsoon-driven annual patterns.

## 5. Forecast generation and evaluation

The user selects a reservoir storage series, a forecast horizon (7, 14 or 30 days) and a model. Tree-based models use recursive forecasts: after predicting the next day, the prediction is added to the input history to create the next day's lag features. LSTM and GRU similarly predict the next-day change and add it to the latest level.

Model comparison uses expanding-window rolling-origin backtesting. The model is trained on an earlier portion of the series, forecasts a later unseen window, and the process is repeated with progressively more historical data. This is more realistic than randomly splitting time-series observations because it preserves chronology.

The evaluation metrics are:

- **MAE:** the average absolute difference between predicted and observed values. It is expressed in the same unit as the target.
- **RMSE:** similar to MAE but penalises large errors more heavily.
- **sMAPE:** expresses the size of the error relative to the scale of actual and predicted values, as a percentage.

The model with the lowest RMSE is highlighted for that particular backtest and horizon. It is not a guarantee that the model will perform best in the future. Metrics must be interpreted alongside MAE, sMAPE, data coverage and model stability.

## 6. Weather information

The app retrieves short-range forecast weather variables from Open-Meteo for the selected reservoir coordinates, including temperature and precipitation. At this stage, weather is displayed as context only. It is not fed into the reservoir models because a consistent historical weather dataset aligned to each reservoir's observation dates has not yet been built.

A future extension would align historical rainfall with reservoir observations and create lagged rainfall features (for example, cumulative rainfall over the previous 7, 14 and 30 days). That would allow a fair experiment to test whether weather variables improve storage forecasts.

## 7. Limitations and next steps

1. Expand the historical reservoir panel to multiple years and more states/reservoirs.
2. Validate the live NWDP download process in the deployed cloud environment and monitor the actual observation date, not only the file's metadata update date.
3. Add date-aligned historical rainfall and other relevant hydrological predictors.
4. Compare models separately by reservoir and forecast horizon.
5. Evaluate deep-learning models only after enough historical observations are available; avoid claiming they are superior based only on model complexity.
6. Add reservoir-specific capacity and operating thresholds before generating any risk alerts.

The key academic contribution is a transparent comparison of statistical, machine-learning and deep-learning approaches using chronological evaluation, while clearly disclosing the limitations of the underlying data.
