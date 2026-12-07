import io
import json
import os
import re
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

st.set_page_config(page_title="JalDrishti | Water Intelligence", page_icon="💧", layout="wide")

NAVY = "#123047"
TEAL = "#078A83"
MUTED = "#667788"

st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1450px;}
    [data-testid="stMetric"] {background:#F5F8FA; border:1px solid #E5EBEF; padding:14px 16px; border-radius:10px;}
    .hero {background:linear-gradient(105deg,#123047,#176B70); padding:24px 28px; border-radius:14px; color:white; margin-bottom:18px;}
    .hero h1 {color:white; margin:0 0 6px 0; font-size:2.1rem;}
    .hero p {color:#D8E8EA; margin:0; font-size:1rem;}
    .small-note {color:#667788; font-size:0.82rem;}
    div[data-testid="stTabs"] button {font-weight:600;}
</style>
""", unsafe_allow_html=True)

DATA_FILES = {
    "Odisha · Rengali (storage)": ("data/reservior_storage_manual_daily_cwc_od_1970_2025.csv", "storage"),
    "Madhya Pradesh · Bargi (water level)": ("data/reservior_water_level_manual_daily_cwc_mp_1970_2025.csv", "level"),
}

def read_csv_safely(file_or_path):
    try:
        return pd.read_csv(file_or_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_or_path, encoding="latin-1")

def standardise_cwc(df, source_name="Uploaded dataset"):
    """Normalise CWC-style daily/hourly reservoir observations without conflating level and storage."""
    cols = {str(c).strip().lower(): c for c in df.columns}
    def find_col(candidates):
        for candidate in candidates:
            if candidate in cols:
                return cols[candidate]
        return None

    date_col = find_col(["data acquisition time", "date", "observation date", "datetime", "timestamp"])
    station_col = find_col(["station", "reservoir", "reservoir name", "station name"])
    state_col = find_col(["state"])
    value_col = find_col([
        "manual daily reservoir storage (mcm)", "reservoir storage (mcm)",
        "storage (mcm)", "storage", "manual daily reservoir water level (m)",
        "reservoir water level (m)", "water level (m)", "water level"
    ])
    if not date_col or not station_col or not value_col:
        raise ValueError("Could not identify date, station and measurement columns. Expected CWC-style columns such as 'Data Acquisition Time', 'Station' and a storage/level field.")

    raw_value_col = str(value_col).lower()
    metric = "storage" if ("storage" in raw_value_col or "mcm" in raw_value_col or "bcm" in raw_value_col) else "level"
    unit = "MCM" if metric == "storage" else "metres"
    timestamps = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
    values = pd.to_numeric(df[value_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    if metric == "storage" and "bcm" in raw_value_col:
        values = values * 1000.0
    out = pd.DataFrame({
        "timestamp": timestamps,
        "date": timestamps.dt.floor("D"),
        "reservoir": df[station_col].astype(str).str.strip(),
        "state": df[state_col].astype(str).str.strip() if state_col else "Not specified",
        "value": values,
        "metric": metric,
        "unit": unit,
        "source": source_name
    }).dropna(subset=["timestamp", "value"])
    out = out[out["reservoir"].ne("") & out["reservoir"].ne("nan")]
    # For multiple readings on one day, keep the last chronologically reported value.
    out = (out.sort_values("timestamp")
              .groupby(["reservoir", "state", "date", "metric", "unit", "source"], as_index=False)
              .tail(1).drop(columns=["timestamp"]))
    return out

@st.cache_data(show_spinner=False)
def load_bundled_data():
    frames = []
    for label, (path, _) in DATA_FILES.items():
        if os.path.exists(path):
            try:
                frames.append(standardise_cwc(read_csv_safely(path), label))
            except Exception:
                pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def get_weather(lat, lon, days=7):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": "temperature_2m,precipitation,precipitation_probability",
        "forecast_days": min(days, 16), "timezone": "auto"
    }
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    hourly = payload.get("hourly", {})
    weather = pd.DataFrame({
        "datetime": pd.to_datetime(hourly.get("time", [])),
        "temperature_c": hourly.get("temperature_2m", []),
        "precipitation_mm": hourly.get("precipitation", []),
        "precipitation_probability": hourly.get("precipitation_probability", [])
    })
    if not weather.empty:
        weather["date"] = weather["datetime"].dt.date
    return weather, payload.get("timezone", "Local time")

def lag_features(series, max_lag=14):
    frame = pd.DataFrame({"y": series})
    for lag in [1, 2, 3, 7, 14]:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    frame["roll_mean_7"] = frame["y"].shift(1).rolling(7).mean()
    frame["roll_std_7"] = frame["y"].shift(1).rolling(7).std()
    frame["dayofyear"] = frame.index.dayofyear
    frame["month"] = frame.index.month
    return frame.dropna()

def forecast_ets(y, horizon):
    """Holt damped-trend exponential smoothing."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=None,
                                 initialization_method="estimated").fit(optimized=True)
    return np.asarray(model.forecast(horizon), dtype=float)


def forecast_sarima(y, horizon):
    """SARIMA with annual seasonality when enough history exists; ARIMA fallback otherwise."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    if len(y) >= 730:
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 365),
                        enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
    else:
        # One year or less cannot identify a robust annual seasonal cycle.
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0),
                        enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
    return np.asarray(model.forecast(horizon), dtype=float)


def lag_features(series):
    frame = pd.DataFrame({"y": series})
    for lag in [1, 2, 3, 7, 14, 21, 30]:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in [7, 14, 30]:
        frame[f"roll_mean_{window}"] = frame["y"].shift(1).rolling(window).mean()
        frame[f"roll_std_{window}"] = frame["y"].shift(1).rolling(window).std()
    frame["dayofyear"] = frame.index.dayofyear
    frame["month"] = frame.index.month
    frame["dayofweek"] = frame.index.dayofweek
    return frame.replace([np.inf, -np.inf], np.nan).dropna()


def recursive_tree_forecast(y, horizon, model):
    train = lag_features(y)
    if len(train) < 45:
        raise ValueError("Insufficient history for lag-based machine learning. At least 75 daily observations are recommended.")
    features = [c for c in train.columns if c != "y"]
    model.fit(train[features], train["y"])
    history = list(y.astype(float).values)
    predictions = []
    for step in range(horizon):
        idx = y.index[-1] + pd.Timedelta(days=step + 1)
        row = {}
        for lag in [1, 2, 3, 7, 14, 21, 30]:
            row[f"lag_{lag}"] = history[-lag]
        for window in [7, 14, 30]:
            row[f"roll_mean_{window}"] = float(np.mean(history[-window:]))
            row[f"roll_std_{window}"] = float(np.std(history[-window:], ddof=1))
        row.update({"dayofyear": idx.dayofyear, "month": idx.month, "dayofweek": idx.dayofweek})
        pred = float(model.predict(pd.DataFrame([row])[features])[0])
        predictions.append(pred)
        history.append(pred)
    return np.asarray(predictions)


def forecast_rf(y, horizon):
    model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)
    return recursive_tree_forecast(y, horizon, model)


def forecast_xgboost(y, horizon):
    model = XGBRegressor(n_estimators=350, max_depth=3, learning_rate=0.035,
                         subsample=0.85, colsample_bytree=0.9, reg_lambda=2.0,
                         objective="reg:squarederror", random_state=42,
                         n_jobs=2, verbosity=0)
    return recursive_tree_forecast(y, horizon, model)


def forecast_recurrent_nn(y, horizon, architecture="LSTM"):
    """Small PyTorch LSTM/GRU for univariate sequence forecasting."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("The deep-learning runtime (PyTorch) is not installed. Install requirements.txt and restart the app.") from exc

    if len(y) < 90:
        raise ValueError("Deep-learning forecasts require at least 90 daily observations; substantially more data is recommended.")

    torch.manual_seed(42)
    torch.set_num_threads(1)
    values = y.astype(float).values
    mean = float(np.mean(values))
    scale = float(np.std(values)) or 1.0
    z = (values - mean) / scale
    lookback = 21
    X, target = [], []
    for i in range(lookback, len(z)):
        X.append(z[i-lookback:i])
        # Predict the next-day change; adding it to the latest level makes recursive forecasts more stable.
        target.append(z[i] - z[i-1])
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(np.asarray(target), dtype=torch.float32).unsqueeze(-1)

    class SequenceNet(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.rnn = nn.LSTM(input_size=1, hidden_size=24, batch_first=True) if kind == "LSTM" else nn.GRU(input_size=1, hidden_size=24, batch_first=True)
            self.dropout = nn.Dropout(0.10)
            self.output = nn.Linear(24, 1)
        def forward(self, x):
            seq, _ = self.rnn(x)
            return self.output(self.dropout(seq[:, -1, :]))

    net = SequenceNet(architecture)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.008, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    net.train()
    epochs = 35
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(net(X_t), y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()

    net.eval()
    history = list(z.astype(float))
    out = []
    with torch.no_grad():
        for _ in range(horizon):
            seq = torch.tensor(history[-lookback:], dtype=torch.float32).view(1, lookback, 1)
            predicted_change = float(net(seq).item())
            next_level_z = history[-1] + predicted_change
            out.append(next_level_z * scale + mean)
            history.append(next_level_z)
    return np.asarray(out, dtype=float)


def forecast_lstm(y, horizon):
    return forecast_recurrent_nn(y, horizon, "LSTM")


def forecast_gru(y, horizon):
    return forecast_recurrent_nn(y, horizon, "GRU")


MODEL_GROUPS = {
    "Statistical": ["Holt damped trend", "SARIMA (annual seasonality when supported)"],
    "Machine learning": ["Random Forest", "XGBoost"],
    "Deep learning": ["LSTM", "GRU"],
}
MODEL_FUNCTIONS = {
    "Holt damped trend": forecast_ets,
    "SARIMA (annual seasonality when supported)": forecast_sarima,
    "Random Forest": forecast_rf,
    "XGBoost": forecast_xgboost,
    "LSTM": forecast_lstm,
    "GRU": forecast_gru,
}


def run_backtest(y, horizon, n_splits=3):
    """Compare models on the same chronological forecast origins and horizon."""
    rows = []
    min_train = max(90, int(len(y) * 0.55))
    possible = len(y) - min_train - horizon
    if possible < 0:
        return pd.DataFrame()
    origins = sorted(set(np.linspace(
        min_train, len(y) - horizon, num=min(n_splits, max(1, possible + 1)), dtype=int
    )))
    for model_name, fn in MODEL_FUNCTIONS.items():
        actual_all, pred_all, failures = [], [], 0
        for origin in origins:
            train = y.iloc[:origin]
            actual = y.iloc[origin:origin + horizon].values
            try:
                pred = np.asarray(fn(train, horizon), dtype=float)
                if len(pred) != len(actual) or not np.isfinite(pred).all():
                    failures += 1
                    continue
                actual_all.extend(actual.tolist())
                pred_all.extend(pred.tolist())
            except Exception:
                failures += 1
        category = next((g for g, names in MODEL_GROUPS.items() if model_name in names), "Other")
        if actual_all:
            actual_arr, pred_arr = np.asarray(actual_all), np.asarray(pred_all)
            mae = mean_absolute_error(actual_arr, pred_arr)
            rmse = np.sqrt(mean_squared_error(actual_arr, pred_arr))
            denom = np.maximum((np.abs(actual_arr) + np.abs(pred_arr)) / 2, 1e-6)
            smape = np.mean(np.abs(actual_arr - pred_arr) / denom) * 100
            rows.append({"Category": category, "Model": model_name, "Status": "Evaluated",
                         "Successful windows": len(actual_all) // horizon, "Failed windows": failures,
                         "Test points": len(actual_all), "MAE (MCM)": mae, "RMSE (MCM)": rmse,
                         "sMAPE (%)": smape})
        else:
            rows.append({"Category": category, "Model": model_name, "Status": "Not evaluated",
                         "Successful windows": 0, "Failed windows": failures, "Test points": 0,
                         "MAE (MCM)": np.nan, "RMSE (MCM)": np.nan, "sMAPE (%)": np.nan})
    return pd.DataFrame(rows).sort_values("RMSE (MCM)", na_position="last")


def run_forecast(y, horizon, model_name):
    return MODEL_FUNCTIONS[model_name](y, horizon)


# Official NWDP resource downloads. These are refreshed by NWIC and are not minute-by-minute feeds.
LIVE_RESOURCES = {
    "CWC Odisha reservoir storage": "https://nwdp.nwic.gov.in/dataset/48b101e1-f642-4730-9150-bfbccc3e34af/resource/63c879d9-e4e0-4773-bfe7-5acf4c31b258/download/reservior_storage_manual_daily_cwc_od_2026_2030.csv",
    "CWC Madhya Pradesh reservoir water level": "https://nwdp.nwic.gov.in/dataset/48b101e1-f642-4730-9150-bfbccc3e34af/resource/082e2abf-e96a-49cc-be0d-172043e6aec4/download/reservior_water_level_manual_daily_cwc_mp_2026_2030.csv",
}

@st.cache_data(ttl=21600, show_spinner=False)
def load_live_cwc_data():
    frames, statuses = [], []
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    for label, url in LIVE_RESOURCES.items():
        try:
            response = requests.get(url, timeout=35, headers={"User-Agent": "JalDrishti/1.0 academic research"})
            response.raise_for_status()
            raw = pd.read_csv(io.BytesIO(response.content))
            clean = standardise_cwc(raw, f"NWDP live refresh · {label}")
            clean = clean[clean["date"] <= today]
            if clean.empty:
                raise ValueError("The downloaded file contained no valid observations dated up to today.")
            frames.append(clean)
            statuses.append({"Source": label, "Status": "Updated", "Latest observation": clean.date.max().strftime("%d %b %Y"), "Records": len(clean), "Details": "Official NWDP CSV fetched during this session"})
        except Exception as exc:
            statuses.append({"Source": label, "Status": "Unavailable — using bundled history", "Latest observation": "—", "Records": 0, "Details": str(exc)[:180]})
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, pd.DataFrame(statuses)

# Sidebar
st.sidebar.markdown("## 💧 JalDrishti")
st.sidebar.caption("Predictive Water Intelligence for India")
st.sidebar.markdown("---")
st.sidebar.markdown("### Data pipeline")
st.sidebar.markdown("- **Reservoir observations:** NWDP catalogue snapshot, refreshed automatically by GitHub Actions")
st.sidebar.markdown("- **Latest CWC feeds:** fetched automatically when the app cache expires")
st.sidebar.markdown("- **Weather:** Open-Meteo forecast API")
st.sidebar.caption("No file uploads or manual data-refresh controls are required. Source publication frequency determines how recent observations can be.")

# Primary data is the India-wide NWDP snapshot refreshed by GitHub Actions.
# Legacy bundled samples are deliberately not loaded as current observations.
@st.cache_data(ttl=900, show_spinner=False)
def load_national_snapshot():
    path = 'data/india_reservoir_observations.csv.gz'
    if not os.path.exists(path): return pd.DataFrame()
    try:
        frame = pd.read_csv(path, low_memory=False, compression='gzip')
        frame['date'] = pd.to_datetime(frame['date'], errors='coerce').dt.floor('D')
        frame['value'] = pd.to_numeric(frame['value'], errors='coerce')
        frame['metric'] = frame.get('metric', 'unknown').astype(str).str.lower()
        frame['unit'] = frame.get('unit', 'not specified').astype(str)
        # Convert storage to one common unit before combining sources.
        bcm_mask = frame['metric'].eq('storage') & frame['unit'].str.upper().eq('BCM')
        frame.loc[bcm_mask, 'value'] = frame.loc[bcm_mask, 'value'] * 1000.0
        frame.loc[bcm_mask, 'unit'] = 'MCM'
        frame['source'] = frame.get('source_dataset', 'NWDP national catalogue')
        frame = frame.dropna(subset=['date', 'value'])
        # If upstream data has duplicate dates, retain the last available record for each series/day.
        keys = [c for c in ['reservoir', 'state', 'date', 'metric', 'unit', 'source_dataset'] if c in frame.columns]
        if keys:
            frame = frame.sort_values('date').drop_duplicates(keys, keep='last')
        return frame
    except Exception:
        return pd.DataFrame()

bundled = pd.DataFrame()
live_data, live_status = load_live_cwc_data()
national_data = load_national_snapshot()
national_status = {}
if os.path.exists("data/nwdp_refresh_status.json"):
    try:
        with open("data/nwdp_refresh_status.json", "r", encoding="utf-8") as status_file:
            national_status = json.load(status_file)
    except Exception:
        national_status = {}
parts = [x for x in [national_data, live_data] if not x.empty]
all_data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
if not all_data.empty:
    # Keep labels usable even when a source omits state or reservoir metadata.
    for column, fallback in [("state", "Not specified"), ("reservoir", "Unknown"),
                             ("metric", "unknown"), ("unit", "not specified"),
                             ("source", "NWDP dataset")]:
        if column not in all_data.columns:
            all_data[column] = fallback
        all_data[column] = all_data[column].fillna(fallback).astype(str).str.strip()
    all_data["metric"] = all_data["metric"].str.lower()
    # Normalize inconsistent state labels from federated datasets (blank, abbreviations,
    # one-word regex matches, and state names embedded in dataset titles).
    indian_states = [
        "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
        "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
        "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
        "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
        "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
        "Andaman and Nicobar Islands", "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu",
        "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"
    ]
    state_aliases = {"orissa": "Odisha", "uttaranchal": "Uttarakhand",
                     "jammu & kashmir": "Jammu and Kashmir", "nct of delhi": "Delhi"}
    def canonical_state(value, dataset=""):
        raw = "" if pd.isna(value) else str(value).strip()
        dataset_text = "" if pd.isna(dataset) else str(dataset).strip()
        candidates = [raw, dataset_text]
        for candidate in candidates:
            key = candidate.lower().strip()
            if key in state_aliases:
                return state_aliases[key]
            for state_name in indian_states:
                if key == state_name.lower():
                    return state_name
            padded = " " + re.sub(r"[^a-z]+", " ", key).strip() + " "
            for state_name in sorted(indian_states, key=len, reverse=True):
                state_key = " " + re.sub(r"[^a-z]+", " ", state_name.lower()).strip() + " "
                if state_key in padded:
                    return state_name
        return "Not specified"
    dataset_col = "source_dataset" if "source_dataset" in all_data.columns else None
    all_data["state"] = [
        canonical_state(row.state, getattr(row, "source_dataset", ""))
        for row in all_data.itertuples(index=False)
    ]
    # Prefer newly fetched NWDP rows where the same reservoir/date is present in bundled history.
    all_data["_priority"] = all_data["source"].str.contains("NWDP live refresh", case=False, na=False).astype(int)
    all_data = (all_data.sort_values("_priority")
                .drop_duplicates(["reservoir", "state", "date", "metric", "unit"], keep="last")
                .drop(columns="_priority"))
st.markdown(f"""
<div class="hero">
  <h1>JalDrishti</h1>
  <p>Predictive water intelligence · Reservoir monitoring, forecasting and risk analysis for India</p>
</div>
""", unsafe_allow_html=True)

if all_data.empty:
    st.error("No verified live reservoir observations are available yet. Run the GitHub Actions workflow Refresh India-wide reservoir data and inspect its log. Historical sample CSVs are intentionally not shown as current data.")
    st.stop()

# Overview metrics based on actual source rows
latest_dates = all_data.groupby(["reservoir", "metric"])["date"].max()
latest_records = all_data.merge(latest_dates.rename("latest_date"), on=["reservoir", "metric"])
latest_records = latest_records[latest_records["date"] == latest_records["latest_date"]]
storage_count = all_data.loc[all_data.metric == "storage", "reservoir"].nunique()
level_count = all_data.loc[all_data.metric == "level", "reservoir"].nunique()
latest_overall = all_data["date"].max().strftime("%d %b %Y")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Reservoir series loaded", int(all_data[["reservoir","metric"]].drop_duplicates().shape[0]))
m2.metric("Storage series", int(storage_count))
m3.metric("Water-level series", int(level_count))
m4.metric("Latest observation in files", latest_overall)

st.info("Reservoir observations are loaded automatically from the NWDP national snapshot and available official NWDP feeds. CWC national reservoir bulletins are published weekly; this is not a minute-by-minute telemetry feed. Storage (MCM) and water level (metres) remain separate measures. No manual CSV upload is needed.")
with st.expander("Official data refresh status", expanded=False):
    if national_status:
        st.write(f"Last automatic refresh: {national_status.get('retrieved_at_utc', 'Date not recorded')}")
        st.write(f"Datasets loaded: {national_status.get('datasets_loaded', 'Not reported')} · Reservoir series: {national_status.get('reservoir_series', 'Not reported')} · Observations retained: {national_status.get('records_retained', 'Not reported'):,}" if isinstance(national_status.get('records_retained'), (int, float)) else "Refresh summary is available in the repository workflow log.")
        st.caption("Coverage reflects the datasets that could be read successfully, not every reservoir in India.")
    else:
        st.warning("Automatic refresh information is not available in this app build.")
    st.dataframe(live_status, hide_index=True, use_container_width=True)
    st.caption("The NWDP dataset page identifies these CWC resources as CSV/API data and records its latest metadata update. Actual observation dates are displayed separately from metadata update dates.")

tabs = st.tabs(["Overview", "Reservoir Explorer", "Forecast Lab", "Weather Intelligence", "Methodology"])

with tabs[0]:
    st.subheader("At a glance")
    st.caption("A quick summary of the latest reservoir observations available in the dataset.")
    with st.expander("How to read this screen", expanded=False):
        st.markdown("""
        This is the national-level summary of the observations currently available to JalDrishti.
        - **Reservoir series loaded** counts distinct reservoir-and-measurement combinations, not necessarily unique physical dams.
        - **Storage series** are reported volumes, normally in million cubic metres (MCM).
        - **Water-level series** are heights, normally in metres. They are not interchangeable with storage.
        - The trend chart plots reported observations over time. A gap means the source did not provide an observation for that date; it does not mean the reservoir was empty or unchanged.
        - The latest-observation table shows the newest recorded value for each series. Coverage dates show how much history is available for analysis.
        """)
    left, right = st.columns([1.6, 1])
    with left:
        chart_data = all_data.copy()
        chart_data["series"] = chart_data["reservoir"] + " · " + chart_data["metric"].str.title()
        fig = px.line(chart_data, x="date", y="value", color="series",
                      labels={"date":"Observation date","value":"Observed value","series":"Reservoir series"})
        fig.update_layout(height=390, margin=dict(l=10,r=10,t=20,b=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Latest observation by series")
        summary = (all_data.sort_values("date").groupby(["state","reservoir","metric","unit"], as_index=False).tail(1)
                   [["state","reservoir","date","value","unit"]].sort_values("state"))
        summary["Latest value"] = summary["value"].map(lambda x: f"{x:,.2f}")
        summary["Observation date"] = summary["date"].dt.strftime("%d %b %Y")
        st.dataframe(summary[["state","reservoir","Observation date","Latest value","unit"]].rename(columns={"unit":"Unit"}),
                     hide_index=True, use_container_width=True)
    st.markdown("#### Coverage and data quality")
    coverage = (all_data.groupby(["state","reservoir","metric"], as_index=False)
                .agg(Observations=("value","count"), Start=("date","min"), End=("date","max")))
    coverage["Start"] = coverage["Start"].dt.strftime("%d %b %Y")
    coverage["End"] = coverage["End"].dt.strftime("%d %b %Y")
    st.dataframe(coverage, hide_index=True, use_container_width=True)

with tabs[1]:
    st.subheader("Reservoir explorer")
    with st.expander("What this module does", expanded=False):
        st.markdown("""
        Use this screen to inspect one reservoir measurement series in detail. Select a state, reservoir and measure, then review its historical line chart, observation count, first and latest dates, and the underlying source rows.
        **Why it matters:** before forecasting, check whether the series has enough history, whether observations are frequent and regular, and whether there are long gaps or abrupt changes. The table retains the source label so that individual observations can be traced back to their published dataset.
        """)
    states = ["All India"] + sorted(all_data["state"].unique().tolist())
    state_sel = st.selectbox("State / Union Territory", states, help="Choose a state to narrow the reservoir list. Select All India to see every loaded reservoir.")
    filtered = all_data if state_sel == "All India" else all_data[all_data["state"] == state_sel]
    reservoirs = sorted(filtered["reservoir"].fillna("Unknown").astype(str).unique().tolist())
    reservoir_sel = st.selectbox("2. Reservoir", reservoirs)
    filtered = filtered[filtered["reservoir"].astype(str) == reservoir_sel]
    measures = sorted(filtered["metric"].dropna().astype(str).str.lower().unique().tolist())
    metric_sel = st.selectbox("3. Measure", measures, format_func=lambda x: "Storage" if x == "storage" else "Water level")
    series = filtered[filtered["metric"].astype(str).str.lower() == metric_sel].sort_values("date")
    if not series.empty:
        date_min, date_max = series["date"].min().date(), series["date"].max().date()
        date_window = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)
        if isinstance(date_window, tuple) and len(date_window) == 2:
            series = series[(series["date"].dt.date >= date_window[0]) & (series["date"].dt.date <= date_window[1])]
    if not series.empty:
        unit = series.unit.iloc[0]
        fig = px.line(series, x="date", y="value", markers=True,
                      labels={"date":"Date","value":f"Observed {metric_sel.lower()} ({unit})"})
        fig.update_traces(line=dict(color=TEAL, width=2))
        fig.update_layout(height=400, margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(fig, use_container_width=True)
        c1,c2,c3 = st.columns(3)
        c1.metric("Observations", f"{len(series):,}")
        c2.metric("First observation", series.date.min().strftime("%d %b %Y"))
        c3.metric("Latest observation", series.date.max().strftime("%d %b %Y"))
        st.caption(f"Measurement: {metric_sel}. Unit: {unit}. Source: {', '.join(series.source.unique())}.")
        st.dataframe(series[["date","value","unit","source"]].rename(columns={"date":"Date","value":"Observed value","unit":"Unit","source":"Source"}),
                     hide_index=True, use_container_width=True)
    else:
        st.warning("No observations found for this selection.")

with tabs[2]:
    st.subheader("Forecast lab")
    with st.expander("How forecasting and model comparison work", expanded=False):
        st.markdown("""
        This module predicts one thing only: **daily reservoir storage in MCM**. It does not predict water level, inflow or releases. A reservoir must have at least 180 usable daily observations to enable forecasting. Duplicate same-day readings are reduced to the last reading, BCM is converted to MCM, and only short gaps of up to three days are interpolated.
        - **Holt damped trend:** extends the recent level and trend, while gradually reducing the trend's influence further into the future.
        - **SARIMA:** models autocorrelation and differencing; annual seasonality is used only when at least two years of daily observations are available.
        - **Random Forest:** combines many decision trees trained on recent lags, rolling averages/variation and calendar features.
        - **XGBoost:** builds boosted decision trees sequentially to reduce prediction errors using the same lag-based feature family.
        - **LSTM / GRU:** recurrent neural networks that learn patterns from sequences of the previous 21 observations. Treat these as experimental when history is limited.

        **Rolling-origin comparison** repeatedly trains on earlier observations and tests on later unseen observations. MAE is the average absolute error; RMSE penalises larger misses more strongly; sMAPE expresses error as a percentage using a symmetric denominator. Lower values are better, but scores are only comparable for the same reservoir, measure, frequency and test horizon.

        Forecast ranges are approximate residual-based intervals, not guaranteed 95% coverage. They should not be used for operational reservoir-release decisions.
        """)
    storage_series = all_data[all_data.metric == "storage"].copy()
    if storage_series.empty:
        st.warning("Forecasting is currently enabled for storage series only. Water-level observations are kept separate because converting levels into storage requires reservoir-specific elevation–storage curves.")
    else:
        names = (storage_series["state"] + " · " + storage_series["reservoir"]).drop_duplicates().tolist()
        choice = st.selectbox("Reservoir for forecasting", names)
        st_name, res_name = choice.split(" · ", 1)
        raw = storage_series[(storage_series.state == st_name) & (storage_series.reservoir == res_name)].copy()
        # Forecasts use one daily storage value in MCM. Hourly observations are reduced to the
        # final reading of each day; BCM is converted to MCM; level series are excluded above.
        raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.floor("D")
        raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
        raw["unit"] = raw["unit"].astype(str)
        raw.loc[raw["unit"].str.upper().eq("BCM"), "value"] *= 1000.0
        raw = raw.dropna(subset=["date", "value"]).sort_values("date")
        daily = raw.groupby("date")["value"].last().sort_index()
        if daily.empty:
            st.warning("No valid daily storage observations are available for this reservoir.")
            st.stop()
        observed_daily = daily.asfreq("D")
        missing_before_fill = int(observed_daily.isna().sum())
        # Fill only gaps up to three days. Never drop a long internal gap and then
        # pretend the observations on either side were consecutive: train on the
        # latest uninterrupted daily segment instead.
        filled = observed_daily.interpolate(limit=3, limit_area="inside")
        missing_after_fill = int(observed_daily.isna().sum() - filled.isna().sum())
        last_long_gap = np.flatnonzero(filled.isna().to_numpy())
        segment_start = int(last_long_gap[-1] + 1) if len(last_long_gap) else 0
        y = filled.iloc[segment_start:].dropna()
        horizon = st.select_slider("Forecast horizon", options=[7,14], value=7,
                                   format_func=lambda x: f"{x} days")
        model_group = st.selectbox("Model family", list(MODEL_GROUPS.keys()))
        model_name = st.selectbox("Forecasting model", MODEL_GROUPS[model_group])
        st.caption(f"Training series: {len(y):,} daily values in MCM · {y.index.min().date()} to {y.index.max().date()}")
        st.caption(f"Daily preparation: {len(daily):,} observed dates; {missing_before_fill:,} missing calendar days; {missing_after_fill:,} short-gap days interpolated. Forecasting uses the latest uninterrupted daily segment ({len(y):,} days).")
        if len(y) < 180:
            st.warning("Insufficient history for a dependable comparison. At least 180 usable daily observations are required; forecasts are disabled below this threshold.")
        if missing_before_fill / max(len(observed_daily), 1) > 0.10:
            st.warning("More than 10% of calendar days are missing. Treat this series as low quality; interpolation does not replace real observations.")
        if st.button("Generate forecast", type="primary", disabled=len(y) < 180):
            try:
                pred = run_forecast(y, horizon, model_name)
                future_dates = pd.date_range(y.index.max()+pd.Timedelta(days=1), periods=horizon, freq="D")
                # Residual-bootstrap interval from one-step in-sample fitted residuals is approximated via rolling errors.
                residuals = []
                for i in range(max(90, len(y)-10), len(y)-1):
                    hist = y.iloc[:i]
                    try:
                        p = MODEL_FUNCTIONS[model_name](hist, 1)[0]
                        residuals.append(float(y.iloc[i]-p))
                    except Exception:
                        pass
                spread = float(np.std(residuals, ddof=1)) if len(residuals)>3 else float(y.diff().dropna().std())
                z = 1.96 * spread * np.sqrt(np.arange(1,horizon+1))
                forecast_df = pd.DataFrame({"date":future_dates,"Forecast":pred,"Lower 95%":pred-z,"Upper 95%":pred+z})
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=y.index,y=y.values,name="Historical storage",line=dict(color=NAVY,width=2)))
                fig.add_trace(go.Scatter(x=forecast_df.date,y=forecast_df.Forecast,name=f"{model_name} forecast",line=dict(color=TEAL,width=3)))
                fig.add_trace(go.Scatter(x=list(forecast_df.date)+list(forecast_df.date[::-1]),
                                         y=list(forecast_df["Upper 95%"])+list(forecast_df["Lower 95%"][::-1]),
                                         fill="toself",fillcolor="rgba(7,138,131,0.15)",line=dict(color="rgba(0,0,0,0)"),
                                         name="Approx. 95% interval"))
                fig.update_layout(height=430, xaxis_title="Date", yaxis_title="Storage (MCM)",
                                  margin=dict(l=10,r=10,t=25,b=10), legend_title_text="")
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(forecast_df.round(2),hide_index=True,use_container_width=True)
                st.caption("Intervals are approximate residual-based ranges, not calibrated probabilistic guarantees.")
                st.download_button("Download forecast CSV", forecast_df.to_csv(index=False).encode(),
                                   file_name=f"jaldrishti_{res_name.lower().replace(' ','_')}_forecast.csv",
                                   mime="text/csv")
            except Exception as exc:
                st.error(f"Forecast could not be generated: {exc}")
        st.markdown("#### Rolling-origin model comparison")
        st.caption("Compares two statistical, two machine-learning and two deep-learning models using identical chronological test windows. LSTM and GRU are experimental where historical coverage is short.")
        if st.button("Run model comparison", disabled=len(y) < 180):
            with st.spinner("Backtesting models across expanding historical windows..."):
                results = run_backtest(y, horizon)
            if results.empty:
                st.warning("Not enough observations for the selected horizon and backtesting setup.")
            else:
                st.dataframe(results.round(3),hide_index=True,use_container_width=True)
                evaluated = results[results["Status"] == "Evaluated"].dropna(subset=["RMSE (MCM)"])
                if not evaluated.empty:
                    best = evaluated.iloc[0]
                    st.success(f"Lowest RMSE among evaluated models: {best['Model']} ({best['RMSE (MCM)']:.2f} MCM). This is a historical test result, not a guarantee.")
                    fig = px.bar(evaluated.sort_values("RMSE (MCM)"),x="Model",y="RMSE (MCM)",color="Category",title="Same-date rolling-origin RMSE comparison")
                    fig.update_layout(height=350,margin=dict(l=10,r=10,t=45,b=10))
                    st.plotly_chart(fig,use_container_width=True)
                st.caption("Every model is tested on the same forecast origins and horizon. A model marked Not evaluated failed to produce valid predictions in those windows; it is not assigned a score.")

with tabs[3]:
    st.subheader("Weather intelligence")
    with st.expander("What this module means", expanded=False):
        st.markdown("""
        Choose any reservoir present in the loaded national dataset. JalDrishti looks up the nearest available place name through Open-Meteo and retrieves its short-range forecast.
        - **Rainfall:** total forecast rain over the selected period.
        - **Temperature:** average forecast temperature.
        - **Rain chance:** highest hourly probability for each day.

        Weather is context only. It is not yet connected to historical reservoir inflows or used by the storage forecasting models. A geocoded town/state is a location proxy, not a measurement taken at the dam.
        """)
    st.write("Explore a short-range weather outlook for a reservoir location. Weather forecasts are contextual information in this prototype; they are not yet used as predictors in the storage models.")
    weather_places = (all_data[["state", "reservoir"]].fillna("Not specified")
                     .drop_duplicates().sort_values(["state", "reservoir"]))
    weather_labels = {
        f"{row.reservoir} · {row.state}": (str(row.reservoir), str(row.state))
        for row in weather_places.itertuples(index=False)
    }
    selected_place = st.selectbox("Reservoir location", list(weather_labels.keys()))
    place_name, place_state = weather_labels[selected_place]
    days = st.selectbox("Forecast period", [3, 7, 14], index=1,
                        format_func=lambda x: f"{x} days")
    if st.button("Show weather", type="primary"):
        try:
            search_name = f"{place_name}, {place_state}, India"
            geo_response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": search_name, "count": 5, "language": "en", "format": "json"},
                timeout=15
            )
            geo_response.raise_for_status()
            matches = geo_response.json().get("results", [])
            if not matches:
                # Reservoir names are not always indexed; retry using the state name.
                geo_response = requests.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": place_state, "count": 10, "language": "en", "format": "json"},
                    timeout=15
                )
                geo_response.raise_for_status()
                matches = [x for x in geo_response.json().get("results", []) if x.get("country_code") == "IN"]
            if not matches:
                raise ValueError("Weather coordinates could not be found for this reservoir/state. Try another reservoir in the same state.")
            match = next((x for x in matches if x.get("country_code") == "IN"), matches[0])
            lat, lon = match["latitude"], match["longitude"]
            weather, timezone = get_weather(lat,lon,days)
            if weather.empty:
                st.warning("No weather forecast returned.")
            else:
                daily = weather.groupby("date",as_index=False).agg(
                    Mean_temperature_C=("temperature_c","mean"),
                    Rainfall_mm=("precipitation_mm","sum"),
                    Max_rain_probability_pct=("precipitation_probability","max"))
                c1,c2,c3=st.columns(3)
                c1.metric("Forecast rainfall",f"{daily.Rainfall_mm.sum():.1f} mm")
                c2.metric("Mean temperature",f"{daily.Mean_temperature_C.mean():.1f} °C")
                c3.metric("Timezone",timezone)
                fig=px.bar(daily,x="date",y="Rainfall_mm",labels={"date":"Date","Rainfall_mm":"Forecast rainfall (mm)"})
                fig.update_layout(height=330,margin=dict(l=10,r=10,t=20,b=10))
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(daily.round(1),hide_index=True,use_container_width=True)
        except Exception as exc:
            st.error(f"Weather API request failed: {exc}")

with tabs[4]:
    st.subheader("Methodology, data and limitations")
    st.markdown("This is the technical reference for interpreting the dashboard: where observations come from, how measurements are kept distinct, how forecasts are produced and what the current data cannot support.")
    st.markdown("""
    **Data provenance**
    - Reservoir observations: Central Water Commission (CWC) datasets distributed through the National Water Data Portal (NWDP); the application attempts a live CSV refresh on load using the India-wide NWDP snapshot generated by GitHub Actions; sample CSVs are not labelled as current data.
    - Weather outlook: Open-Meteo forecast API.
    - Every observation retains its source and observation date in the data explorer.

    **Measurement discipline**
    - Storage is converted to million cubic metres (MCM); BCM observations are multiplied by 1,000.
    - Hourly/multiple same-day storage readings are reduced to the last chronologically available daily reading.
    - Water level is measured in metres and is excluded from the storage forecasting target.
    - The application does not convert water level to storage because that requires a reservoir-specific elevation–storage relationship.

    **Forecasting design**
    - Statistical: Holt damped-trend exponential smoothing and SARIMA. Annual seasonality is activated only when at least two years of daily history are available; otherwise SARIMA uses a non-seasonal ARIMA specification.
    - Machine learning: Random Forest and XGBoost use lagged storage, rolling statistics and calendar features.
    - Deep learning: LSTM and GRU recurrent neural networks learn from 21-day input sequences. These are experimental with short historical series.
    - Model comparisons use expanding-window rolling-origin backtesting on common forecast origins and identical horizons, with MAE, RMSE and sMAPE. A failed model is explicitly labelled Not evaluated.
    - Forecasting is enabled only with at least 180 usable daily storage observations. Gaps of up to three consecutive days may be interpolated; longer gaps remain missing and split the usable series.

    **Important limitations**
    - NWDP live-resource availability and observation freshness depend on the source publisher; the app reports the latest observation date and does not equate metadata refresh with a new observation.
    - CWC's national RSMS bulletin is published weekly. This app's direct NWDP refresh is limited to the available resource files and must not be presented as complete national telemetry.
    - A forecast from one year of daily storage cannot robustly learn multi-year monsoon seasonality; deep-learning outputs should be treated as experimental until multi-year data are available.
    - Weather is displayed separately until a date-aligned historical weather dataset is built for model training.
    - Risk thresholds must be configured using reservoir-specific operating rules; generic thresholds are not presented as official alerts.
    - This prototype is for academic and planning exploration, not operational water-release decisions.
    """)
    st.markdown("**Source links**")
    st.markdown("- [NWDP CWC Reservoir Storage / Water-Level dataset](https://nwdp.nwic.gov.in/en/dataset/reservoir-water-level-manual-daily-centre-water-commission_cwc)")
    st.markdown("- [National Water Data Portal](https://nwdp.nwic.gov.in/)")
    st.markdown("- [Central Water Commission Reservoir Storage Monitoring System](https://rsms.cwc.gov.in/frameWork/web/public-dashboard)")
    st.markdown("- [Open-Meteo API documentation](https://open-meteo.com/en/docs)")

st.markdown("---")
st.markdown("<div class='small-note'>JalDrishti · Academic prototype · Data freshness is shown from source observations · Not an official CWC product</div>", unsafe_allow_html=True)
