# JalDrishti — Professor's Methodology Guide

## 1. Project objective

JalDrishti is an academic reservoir-forecasting prototype. It examines whether historical observations can be used to forecast two distinct variables:

1. Reservoir storage, measured in million cubic metres (MCM).
2. Reservoir water level, measured in metres.

The academic contribution is a comparative evaluation of statistical, machine-learning and deep-learning methods under different data frequencies and data-availability conditions. The application is a research demonstration, not an operational control system.

## 2. Data coverage and the reason for changing the approach

The first version of the app selected a reservoir, filtered to storage only, converted the series to daily frequency and required at least 180 usable daily observations after gap handling. This created two avoidable restrictions:

- It excluded all water-level series, even when those series had useful historical coverage.
- It rejected series reported weekly or monthly, even when their lower-frequency histories were adequate for forecasting.

The December 7, 2026 audit examined the national NWDP observation snapshot and the two bundled historical CWC files. It identified 95 reservoir/measurement series: 18 storage series and 77 water-level series.

After frequency aggregation and short-gap handling, the app's initial statistical eligibility counts were:

| Frequency | Storage | Water level | Total |
|---|---:|---:|---:|
| Daily | 1 | 0 | 1 |
| Weekly | 1 | 0 | 1 |
| Monthly | 14 | 63 | 77 |
| Yearly | 15 | 50 | 65 |

Monthly is therefore the default forecasting frequency. These figures describe data readiness, not model accuracy. The app displays the last actual observation date and warns when the data is more than 90 days old.

## 3. Data preparation

1. Load the refreshed national NWDP observation snapshot.
2. Load the bundled CWC historical storage and water-level files so that historical series are not silently omitted.
3. Standardise dates, reservoir names, state names, measurement types and units.
4. Resolve known state-code values and prefer exact `State` headers over `State LGD Code` headers.
5. Convert storage recorded in BCM to MCM. Keep water level in metres.
6. Reduce multiple observations on one calendar date to the last valid reading.
7. For weekly, monthly and yearly series, select the last genuine observation in each period. Do not sum storage or water-level readings.
8. Interpolate only short internal gaps: up to three daily periods, one weekly period or one monthly period. Yearly values are not interpolated.
9. Use the latest continuous usable segment after any unfilled gap. Report the number of usable observations and interpolated periods.

Storage and water level are never combined. Water level cannot be converted into storage without a reservoir-specific elevation-storage curve.

## 4. Forecasting frequencies and horizons

| Frequency | Forecast horizons |
|---|---|
| Daily | 7, 14 and 30 days |
| Weekly | 4, 8 and 12 weeks |
| Monthly | 3, 6 and 12 months |
| Yearly | 1, 2 and 3 years |

Aggregation changes the temporal resolution of the target. It does not create additional independent observations. A monthly forecast is interpreted as a monthly estimate, not as a daily prediction.

## 5. Forecasting models

### Statistical models

**Holt damped-trend exponential smoothing** estimates the current level and trend, gradually reducing the influence of the trend as the forecast extends.

**SARIMA** models autocorrelation, differencing and seasonal behaviour. A seasonal component is used only when enough observations exist for the selected frequency; otherwise the model uses a non-seasonal specification.

### Machine-learning models

**Random Forest** averages predictions from multiple decision trees. Inputs include lagged values, rolling means, rolling standard deviations and calendar features.

**XGBoost** builds trees sequentially, with each new tree attempting to correct errors from the existing ensemble. It uses the same frequency-specific lag and calendar inputs as Random Forest.

### Deep-learning models

**LSTM (Long Short-Term Memory)** learns sequential patterns from a lookback window of prior observations and predicts the next change.

**GRU (Gated Recurrent Unit)** uses a simpler recurrent gating structure and provides a second deep-learning architecture for comparison.

Deep-learning models are not forced onto short series. They are marked not eligible until the selected frequency has sufficient training history.

### Minimum observations by model family

| Frequency | Statistical | Machine learning | Deep learning |
|---|---:|---:|---:|
| Daily | 60 | 90 | 180 |
| Weekly | 26 | 52 | 104 |
| Monthly | 18 | 36 | 60 |
| Yearly | 8 | 25 | 40 |

The thresholds are eligibility gates, not claims that every series above the threshold is automatically reliable. Actual performance is assessed through backtesting.

## 6. Forecast evaluation

Model comparison uses expanding-window rolling-origin evaluation. Each model is trained on an earlier portion of the series and tested on later unseen observations. Eligible models use the same forecast horizon and chronological test windows.

Metrics:

- **MAE:** average absolute forecast error, in the target's unit.
- **RMSE:** penalises large errors more heavily and is the primary ranking metric.
- **sMAPE:** expresses error relative to the scale of actual and predicted values; interpret cautiously when values approach zero.

A model is scored only if it completes all assigned test windows. Models with insufficient observations are marked not eligible rather than being forced into the comparison.

## 7. Experimental rainfall predictor

A separate validation pipeline tests whether rainfall improves monthly reservoir forecasting over the period where both variables are observed. It uses CWC rainfall resources distributed through NWDP for Madhya Pradesh and Odisha and pairs them with the corresponding bundled CWC reservoir series.

Rainfall is aggregated to daily station totals and then to a state-level mean of station monthly totals. This is an area-level proxy, not catchment rainfall; it must not be described as a physically measured reservoir catchment input. The model uses lagged rainfall only: previous-month rainfall and the previous three months' cumulative rainfall. This avoids using contemporaneous or future rainfall that would not be known at a one-month-ahead forecast origin.

The validation compares two Random Forest specifications on the exact same paired monthly observations:
1. Baseline: lagged reservoir target, rolling target average and calendar seasonality.
2. Augmented: the same inputs plus lagged rainfall features.

Evaluation uses expanding-window, one-month-ahead predictions. The smaller overlapping period is intentional: the multivariate comparison is performed only where both target and rainfall observations exist. The rainfall model should be added to the main application only if it improves out-of-sample metrics consistently and the rainfall proxy is considered sufficiently defensible. Until then, the primary application remains a univariate comparison.

## 8. Data limitations and interpretation

- The national NWDP snapshot is a collection of successfully ingested resources, not a complete census of all Indian reservoirs.
- CWC's RSMS national bulletin is weekly, not continuous telemetry. The current release does not claim to have ingested its PDF history because the public index returns HTTP 401 to the GitHub Actions runner.
- Some NWDP observations are stale. A forecast is anchored to the last actual observation, and the app warns when it is more than 90 days old.
- Lower-frequency aggregation increases the number of usable series but reduces temporal resolution.
- Forecasts are academic estimates and must not be used for operational dam-release decisions.
