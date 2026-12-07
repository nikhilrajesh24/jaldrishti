# JalDrishti national data coverage and provenance

## Scope
JalDrishti is designed for India-wide reservoir intelligence. State-specific CWC/NWDP files are inputs, not the national coverage definition.

## Official national source
CWC's Reservoir Storage Monitoring System (RSMS) publishes a national weekly reservoir storage bulletin. Government of India disclosures state CWC monitored 166 reservoirs as of 4 December 2025; a Parliamentary answer in July 2025 described weekly bulletin publication and 161 monitored reservoirs at that point. Counts can change, so the application must read the actual bulletin's reservoir list and report the bulletin date rather than hard-code a count.

Sources:
- https://www.pib.gov.in/PressReleasePage.aspx?PRID=2198929
- https://sansad.in/getFile/lsapps/loksabhaquestions/annex/185/AS170_ITOH3Z.pdf?source=lsapps
- https://rsms.cwc.gov.in/frameWork/web/public-dashboard

## Data layers
1. National weekly storage: parse the latest official CWC RSMS bulletin (typically PDF/HTML as published) into reservoir-level rows with bulletin date, reservoir, state, basin, live storage, full reservoir capacity, percentage filled, previous-year and normal comparisons when present.
2. Station-level daily/manual observations: consume NWDP CSV/API resources by discovery/catalogue, not a hard-coded Odisha/MP-only list. Retain source resource ID and retrieval timestamp.
3. Weather: Open-Meteo forecasts for mapped reservoir coordinates. Historical weather is a separate data set and should only enter models once date-aligned.
4. Historical observations: retain all accepted vintages and never silently substitute an older value as new.

## Data quality and honest coverage
- National coverage is only claimed for reservoirs actually present in a successfully parsed CWC national bulletin.
- Station-level daily coverage is reported separately from weekly national storage.
- Missing, stale, unavailable, and forecast-ready statuses are explicit.
- Storage (BCM/MCM) and water level (metres) are never combined or converted without a reservoir-specific elevation-storage curve.
- Forecast horizons respect source frequency; weekly observations do not create daily-resolution truth.
- No synthetic data or stale fallback may be labelled as current observations.

## Forecasting
Compare Holt damped trend, SARIMA, Random Forest, XGBoost, LSTM and GRU using chronological rolling-origin evaluation. Model eligibility depends on series length and frequency. Deep-learning results are marked experimental when historical coverage is insufficient. Evaluation metrics: MAE, RMSE and sMAPE.

## Important publication cadence
CWC national RSMS data is a weekly bulletin, not a continuously streaming national telemetry API. Some reservoirs have telemetry; other reporting is entered by project authorities. JalDrishti must show the actual publication/observation date and not market this source as minute-by-minute live data.
