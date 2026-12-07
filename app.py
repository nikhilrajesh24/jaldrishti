import os
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
st.set_page_config(page_title="JalDrishti | Forecast comparison", page_icon="💧", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1250px;padding-top:1.5rem}
.hero{background:linear-gradient(110deg,#123047,#176B70);padding:22px 26px;border-radius:12px;color:white;margin-bottom:18px}
.hero h1{color:white;margin:0;font-size:2rem}
.hero p{color:#dce9ec;margin:6px 0 0}
</style>
<div class="hero"><h1>JalDrishti</h1><p>Reservoir storage and water-level forecasting across daily, weekly, monthly and annual frequencies</p></div>
""",unsafe_allow_html=True)

STATE_CODE_MAP = {"2":"Himachal Pradesh","3":"Punjab","5":"Uttarakhand","6":"Haryana","11":"Sikkim","19":"West Bengal","20":"Jharkhand","21":"Odisha","23":"Madhya Pradesh","24":"Gujarat","27":"Maharashtra","28":"Andhra Pradesh","29":"Karnataka","30":"Goa","32":"Kerala","33":"Tamil Nadu"}
STATE_NAMES = ["Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh","Goa","Gujarat","Haryana","Himachal Pradesh","Jharkhand","Karnataka","Kerala","Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram","Nagaland","Odisha","Punjab","Rajasthan","Sikkim","Tamil Nadu","Telangana","Tripura","Uttar Pradesh","Uttarakhand","West Bengal"]
ACTIVE_FREQ = "D"
ACTIVE_SEASONAL_PERIOD = 365
ACTIVE_LAGS = [1,2,3,7,14,21,30]
ACTIVE_WINDOWS = [7,14,30]

@st.cache_data(ttl=900,show_spinner=False)
def load_national_snapshot():
    parts = []
    national_path = "data/india_reservoir_observations.csv.gz"
    if os.path.exists(national_path):
        frame = pd.read_csv(national_path, low_memory=False, compression="gzip")
        if {"date","value","reservoir"}.issubset(frame.columns):
            for col, default in [("metric","unknown"),("unit","not specified"),("state","Not specified"),("source_dataset","NWDP national catalogue")]:
                if col not in frame: frame[col] = default
            parts.append(frame[["date","value","reservoir","state","metric","unit","source_dataset"]])

    legacy_files = [
        ("data/reservior_storage_manual_daily_cwc_od_1970_2025.csv","storage","MCM","Odisha"),
        ("data/reservior_water_level_manual_daily_cwc_mp_1970_2025.csv","level","metres","Madhya Pradesh"),
    ]
    for file_path, metric, unit, state_name in legacy_files:
        if not os.path.exists(file_path): continue
        legacy = pd.read_csv(file_path, low_memory=False)
        date_col = next((x for x in legacy.columns if "data acquisition time" in x.lower()), None)
        station_col = next((x for x in legacy.columns if x.lower() in {"station","reservoir","reservoir name"}), None)
        value_col = next((x for x in legacy.columns if "storage" in x.lower() or "water level" in x.lower()), None)
        if not date_col or not station_col or not value_col: continue
        parts.append(pd.DataFrame({
            "date":pd.to_datetime(legacy[date_col],errors="coerce",dayfirst=True),
            "value":pd.to_numeric(legacy[value_col].astype(str).str.replace(",","",regex=False),errors="coerce"),
            "reservoir":legacy[station_col].astype(str).str.strip(),
            "state":state_name,
            "metric":metric,"unit":unit,"source_dataset":"Bundled CWC historical observations"
        }))
    if not parts: return pd.DataFrame()
    frame = pd.concat(parts,ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"],errors="coerce",dayfirst=True).dt.floor("D")
    frame["value"] = pd.to_numeric(frame["value"],errors="coerce")
    for col, default in [("metric","unknown"),("unit","not specified"),("state","Not specified"),("source_dataset","Unknown source")]:
        frame[col] = frame[col].fillna(default).astype(str).str.strip()
    frame["reservoir"] = frame["reservoir"].fillna("Unknown").astype(str).str.strip()
    frame["metric"] = frame["metric"].str.lower().replace({"water level":"level","reservoir level":"level"})
    def fix_state(row):
        state = row["state"]
        if state in STATE_CODE_MAP: return STATE_CODE_MAP[state]
        if state.lower() in {"reservoir","not specified","nan",""}:
            source = row["source_dataset"].lower()
            return next((name for name in STATE_NAMES if name.lower() in source), state)
        return state
    frame["state"] = frame.apply(fix_state,axis=1)
    bcm = frame["metric"].eq("storage") & frame["unit"].str.upper().eq("BCM")
    frame.loc[bcm,"value"] *= 1000
    frame.loc[bcm,"unit"] = "MCM"
    frame = frame.dropna(subset=["date","value"])
    frame = frame[frame["metric"].isin(["storage","level"])]
    frame = frame[frame["reservoir"].ne("") & frame["reservoir"].ne("nan")]
    frame = frame.sort_values(["date","source_dataset"])
    frame = frame.drop_duplicates(["reservoir","state","date","metric","unit"],keep="last")
    return frame

def forecast_ets(y, horizon):
    """Holt damped-trend exponential smoothing."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=None,
                                 initialization_method="estimated").fit(optimized=True)
    return np.asarray(model.forecast(horizon), dtype=float)


def forecast_sarima(y, horizon):
    """SARIMA with annual seasonality when enough history exists; ARIMA fallback otherwise."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    if ACTIVE_SEASONAL_PERIOD and len(y) >= 2 * ACTIVE_SEASONAL_PERIOD:
        period = ACTIVE_SEASONAL_PERIOD
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(1, 1, 1, period),
                        enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
    else:
        # One year or less cannot identify a robust annual seasonal cycle.
        model = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0),
                        enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=80)
    return np.asarray(model.forecast(horizon), dtype=float)


def lag_features(series):
    frame = pd.DataFrame({"y":series})
    for lag in ACTIVE_LAGS: frame[f"lag_{lag}"] = frame["y"].shift(lag)
    for window in ACTIVE_WINDOWS:
        frame[f"roll_mean_{window}"] = frame["y"].shift(1).rolling(window).mean()
        frame[f"roll_std_{window}"] = frame["y"].shift(1).rolling(window).std()
    frame["dayofyear"] = frame.index.dayofyear
    frame["month"] = frame.index.month
    frame["dayofweek"] = frame.index.dayofweek
    return frame.replace([np.inf,-np.inf],np.nan).dropna()


def recursive_tree_forecast(y, horizon, model):
    train = lag_features(y)
    if len(train) < 20: raise ValueError("Not enough training rows remain after constructing lag features.")
    features = [col for col in train.columns if col != "y"]
    model.fit(train[features],train["y"])
    history = list(y.astype(float).values)
    predictions = []
    offset = pd.tseries.frequencies.to_offset(ACTIVE_FREQ)
    for step in range(horizon):
        idx = y.index[-1] + offset * (step + 1)
        row = {}
        for lag in ACTIVE_LAGS: row[f"lag_{lag}"] = history[-lag]
        for window in ACTIVE_WINDOWS:
            row[f"roll_mean_{window}"] = float(np.mean(history[-window:]))
            row[f"roll_std_{window}"] = float(np.std(history[-window:],ddof=1)) if len(history)>=2 else 0.0
        row.update({"dayofyear":idx.dayofyear,"month":idx.month,"dayofweek":idx.dayofweek})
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

    lookback = min(21,max(4,len(y)//5))
    if len(y) < lookback + 12:
        raise ValueError("Not enough sequential training windows remain for this deep-learning model.")

    torch.manual_seed(42)
    torch.set_num_threads(1)
    values = y.astype(float).values
    mean = float(np.mean(values))
    scale = float(np.std(values)) or 1.0
    z = (values - mean) / scale
    X, target = [], []
    for i in range(lookback, len(z)):
        X.append(z[i-lookback:i])
        # Predict the next-period change; adding it to the latest level makes recursive forecasts more stable.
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


def model_minimums(frequency):
    return {
        "daily":{"Statistical":60,"Machine learning":90,"Deep learning":180},
        "weekly":{"Statistical":26,"Machine learning":52,"Deep learning":104},
        "monthly":{"Statistical":18,"Machine learning":36,"Deep learning":60},
        "yearly":{"Statistical":8,"Machine learning":25,"Deep learning":40},
    }[frequency]


def run_backtest(y,horizon,n_splits=3,frequency="daily"):
    """Evaluate eligible models on identical chronological test windows."""
    rows=[]
    minimums=model_minimums(frequency)
    category_for={name:group for group,names in MODEL_GROUPS.items() for name in names}
    lookback=min(21,max(4,len(y)//5))
    category_train_minimums={
        "Statistical":max(8,horizon+5),
        "Machine learning":max(max(ACTIVE_LAGS)+20,horizon+8),
        "Deep learning":max(lookback+20,horizon+8),
    }
    eligible_categories={category for category,required in minimums.items() if len(y)>=required}
    # Use one shared set of forecast origins for every eligible model family.
    min_train=max([category_train_minimums[c] for c in eligible_categories],default=8)
    last_origin=len(y)-horizon
    origins=(sorted(set(np.linspace(min_train,last_origin,
             num=min(n_splits,last_origin-min_train+1),dtype=int)))
             if last_origin>min_train else [])
    for model_name,fn in MODEL_FUNCTIONS.items():
        category=category_for.get(model_name,"Other")
        required=minimums[category]
        if len(y)<required:
            rows.append({"Approach":category,"Model":model_name,"Status":f"Not eligible: needs {required} periods",
                         "Test windows":0,"Failed windows":0,"Test points":0,"MAE":np.nan,"RMSE":np.nan,"sMAPE (%)":np.nan})
            continue
        if not origins:
            rows.append({"Approach":category,"Model":model_name,"Status":"Insufficient holdout history",
                         "Test windows":0,"Failed windows":0,"Test points":0,"MAE":np.nan,"RMSE":np.nan,"sMAPE (%)":np.nan})
            continue
        actual_all,pred_all,failures=[],[],0
        for origin in origins:
            train=y.iloc[:origin]
            actual=y.iloc[origin:origin+horizon].to_numpy(dtype=float)
            try:
                pred=np.asarray(fn(train,horizon),dtype=float)
                if len(pred)!=horizon or not np.isfinite(pred).all(): raise ValueError("Invalid model predictions")
                actual_all.extend(actual.tolist()); pred_all.extend(pred.tolist())
            except Exception:
                failures+=1
        if failures==0 and len(actual_all)==len(origins)*horizon:
            actual_arr,pred_arr=np.asarray(actual_all),np.asarray(pred_all)
            mae=mean_absolute_error(actual_arr,pred_arr)
            rmse=float(np.sqrt(mean_squared_error(actual_arr,pred_arr)))
            denom=np.maximum((np.abs(actual_arr)+np.abs(pred_arr))/2,1e-6)
            smape=float(np.mean(np.abs(actual_arr-pred_arr)/denom)*100)
            rows.append({"Approach":category,"Model":model_name,"Status":"Evaluated","Test windows":len(origins),
                         "Failed windows":0,"Test points":len(actual_all),"MAE":mae,"RMSE":rmse,"sMAPE (%)":smape})
        else:
            rows.append({"Approach":category,"Model":model_name,"Status":"Failed on one or more test windows",
                         "Test windows":0,"Failed windows":failures,"Test points":0,"MAE":np.nan,"RMSE":np.nan,"sMAPE (%)":np.nan})
    return pd.DataFrame(rows).sort_values("RMSE",na_position="last")


def run_forecast(y, horizon, model_name):
    return MODEL_FUNCTIONS[model_name](y, horizon)




def prepare_frequency_series(group, frequency):
    config = frequency_config[frequency]
    observed = group.groupby("date")["value"].last().sort_index()
    observed.index = pd.DatetimeIndex(observed.index)
    periods = observed.resample(config["freq"]).last()
    filled = periods.interpolate(limit=config["interpolate"], limit_area="inside") if config["interpolate"] > 0 else periods.copy()
    remaining = np.flatnonzero(filled.isna().to_numpy())
    start = int(remaining[-1] + 1) if len(remaining) else 0
    usable = filled.iloc[start:].dropna()
    return usable, observed, int(periods.isna().sum()), int(filled.notna().sum() - periods.notna().sum())


data=load_national_snapshot()
if data.empty:
    st.error("No supported reservoir observations were found in the repository data files.")
    st.stop()

metric_labels={"storage":"Storage (MCM)","level":"Water level (metres)"}
available_metrics=[m for m in ["storage","level"] if m in data["metric"].unique()]
metric_choice=st.radio("Forecast variable",available_metrics,horizontal=True,format_func=lambda v:metric_labels[v])
series_data=data[data["metric"].eq(metric_choice)].copy()
frequency_labels={"daily":"Daily","weekly":"Weekly","monthly":"Monthly","yearly":"Yearly"}
frequency_config={
 "daily":{"freq":"D","seasonal":365,"lags":[1,2,3,7,14,21,30],"windows":[7,14,30],"horizons":[7,14,30],"interpolate":3,"unit":"days"},
 "weekly":{"freq":"W-SUN","seasonal":52,"lags":[1,2,3,4,8,13],"windows":[4,8,13],"horizons":[4,8,12],"interpolate":1,"unit":"weeks"},
 "monthly":{"freq":pd.offsets.MonthEnd(),"seasonal":12,"lags":[1,2,3,6,12],"windows":[3,6,12],"horizons":[3,6,12],"interpolate":1,"unit":"months"},
 "yearly":{"freq":pd.offsets.YearEnd(),"seasonal":None,"lags":[1,2,3],"windows":[2,3],"horizons":[1,2,3],"interpolate":0,"unit":"years"},
}

# NATIONAL / STATE STORAGE FORECAST
st.subheader("India-wide and state-wise storage forecasting")
st.caption("This panel forecasts the sum of a fixed group of reservoirs with overlapping observations. It is a common-panel estimate, not a claim that every Indian reservoir is covered. Storage is additive; water levels are not.")
agg_data = data[data["metric"].eq("storage")].copy()
known_states = sorted(s for s in agg_data["state"].dropna().astype(str).unique()
                      if s not in {"Reservoir", "Not specified", "", "nan", "Unknown"})
geo_options = ["India"] + sorted(set(STATE_NAMES).union(known_states))
geo = st.selectbox("Forecast geography", geo_options, key="aggregate_geography")
agg_freq = st.selectbox("Aggregate forecast frequency", list(frequency_labels),
                        index=2, format_func=lambda v: frequency_labels[v],
                        key="aggregate_frequency")
agg_cfg = frequency_config[agg_freq]
agg_minimum = model_minimums(agg_freq)["Statistical"]
ACTIVE_FREQ = agg_cfg["freq"]
ACTIVE_SEASONAL_PERIOD = agg_cfg["seasonal"]
ACTIVE_LAGS = agg_cfg["lags"]
ACTIVE_WINDOWS = agg_cfg["windows"]

if geo != "India":
    agg_data = agg_data[agg_data["state"].astype(str).eq(geo)]

candidate_series = []
for (st_name, res_name), grp in agg_data.groupby(["state", "reservoir"]):
    series, _, _, _ = prepare_frequency_series(grp, agg_freq)
    if len(series) >= agg_minimum:
        candidate_series.append((str(st_name), str(res_name), series))

# Greedily retain a fixed reservoir panel with a common time window.
# A reservoir is added only if the shared window still meets the statistical minimum.
candidate_series.sort(key=lambda item: (item[2].index.max(), len(item[2])), reverse=True)
panel = []
common_dates = None
for st_name, res_name, series in candidate_series:
    proposed = series.index if common_dates is None else common_dates.intersection(series.index)
    if len(proposed) >= agg_minimum:
        panel.append((st_name, res_name, series))
        common_dates = proposed
if panel and len(panel) >= 2:
    common_dates = common_dates.sort_values()
    aggregate = pd.Series(0.0, index=common_dates)
    for _, _, series in panel:
        aggregate = aggregate.add(series.reindex(common_dates), fill_value=0.0)
    aggregate.name = "Common-panel storage (MCM)"
    p1, p2, p3 = st.columns(3)
    p1.metric("Reservoirs in fixed panel", len(panel))
    p2.metric("Common historical periods", len(aggregate))
    p3.metric("Latest common period", aggregate.index.max().strftime("%d %b %Y"))
    st.caption("Included reservoirs: " + ", ".join(f"{s} — {r}" for s, r, _ in panel))
    if len(candidate_series) > len(panel):
        st.info(f"{len(candidate_series) - len(panel)} otherwise eligible reservoir series were excluded because they did not share enough dates with this fixed panel.")
    agg_horizon = st.radio("Aggregate forecast horizon", agg_cfg["horizons"],
                           horizontal=True,
                           format_func=lambda v: f"{v} {agg_cfg['unit']}",
                           key="aggregate_horizon")
    agg_results_key = (geo, agg_freq, int(agg_horizon), len(aggregate), str(aggregate.index.max()))
    if st.button("Compare models for this geography", key="aggregate_compare", type="primary"):
        with st.spinner("Evaluating statistical, ML and DL models on common chronological test windows..."):
            st.session_state["aggregate_results"] = run_backtest(
                aggregate, int(agg_horizon), n_splits=3, frequency=agg_freq)
            st.session_state["aggregate_results_key"] = agg_results_key
    agg_results = st.session_state.get("aggregate_results")
    if agg_results is not None and st.session_state.get("aggregate_results_key") == agg_results_key:
        agg_evaluated = agg_results[agg_results["Status"].eq("Evaluated")]
        if not agg_evaluated.empty:
            agg_family = (agg_evaluated.groupby("Approach", as_index=False)
                          .agg(**{"Mean RMSE": ("RMSE", "mean"),
                                  "Models evaluated": ("Model", "count")})
                          .sort_values("Mean RMSE"))
            st.dataframe(agg_family.round(3), hide_index=True, use_container_width=True)
            st.dataframe(agg_results.round(3), hide_index=True, use_container_width=True)
        else:
            st.warning("No model completed the common test windows. See eligibility and failure statuses below.")
            st.dataframe(agg_results.round(3), hide_index=True, use_container_width=True)
    eligible_agg_models = []
    for model_name in MODEL_FUNCTIONS:
        family_name = next((g for g, names in MODEL_GROUPS.items() if model_name in names), "Other")
        if len(aggregate) >= model_minimums(agg_freq)[family_name]:
            eligible_agg_models.append(model_name)
    if eligible_agg_models:
        agg_model = st.selectbox("Model for aggregate forecast", eligible_agg_models,
                                 key="aggregate_forecast_model")
        if st.button("Generate geographic forecast", key="aggregate_generate"):
            try:
                pred = run_forecast(aggregate, int(agg_horizon), agg_model)
                offset = pd.tseries.frequencies.to_offset(agg_cfg["freq"])
                future = pd.date_range(aggregate.index.max() + offset,
                                       periods=int(agg_horizon), freq=agg_cfg["freq"])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=aggregate.index, y=aggregate.values,
                                         name="Historical common-panel total",
                                         line=dict(color="#123047", width=2)))
                fig.add_trace(go.Scatter(x=future, y=pred, name=f"{agg_model} forecast",
                                         line=dict(color="#078A83", width=3)))
                fig.update_layout(height=350, xaxis_title="Date",
                                  yaxis_title="Storage (MCM)",
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(pd.DataFrame({"Date": future,
                                           "Forecast storage (MCM)": pred}).round(3),
                             hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f"Geographic forecast failed: {exc}")
else:
    st.warning(
        f"{geo}: fewer than two reservoir series share at least {agg_minimum} "
        f"{agg_freq} periods. A defensible aggregate forecast cannot be produced "
        "from the currently loaded observations. Individual reservoir forecasts remain available below."
    )
st.divider()

st.subheader("1. Select reservoir and observation frequency")
frequency=st.selectbox("Observation frequency",list(frequency_labels),index=2,format_func=lambda v:frequency_labels[v])
ACTIVE_FREQ=frequency_config[frequency]["freq"]
ACTIVE_SEASONAL_PERIOD=frequency_config[frequency]["seasonal"]
ACTIVE_LAGS=frequency_config[frequency]["lags"]
ACTIVE_WINDOWS=frequency_config[frequency]["windows"]
minimum=model_minimums(frequency)["Statistical"]

eligible_choices=[]
unavailable=[]
for (state,reservoir),group in series_data.groupby(["state","reservoir"]):
    usable,_,_,_=prepare_frequency_series(group,frequency)
    label=f"{state} · {reservoir}"
    if len(usable)>=minimum:
        eligible_choices.append(label)
    else:
        unavailable.append({"Reservoir":label,"Usable periods":len(usable),"Required":minimum})
st.metric("Reservoirs eligible for statistical forecasting",f"{len(eligible_choices)} / {series_data[['state','reservoir']].drop_duplicates().shape[0]}")
if unavailable:
    with st.expander(f"View {len(unavailable)} reservoirs with insufficient history"):
        st.dataframe(pd.DataFrame(unavailable).sort_values("Usable periods",ascending=False),hide_index=True,use_container_width=True)
if not eligible_choices:
    st.warning("No reservoirs meet the minimum statistical-history requirement at this frequency. Try a lower frequency or inspect the source data.")
    st.stop()
selected=st.selectbox("Reservoir",sorted(eligible_choices))
state_name,reservoir_name=selected.split(" · ",1)
raw=series_data[(series_data["state"]==state_name)&(series_data["reservoir"]==reservoir_name)].copy().sort_values("date")
y,observed,missing_periods,interpolated=prepare_frequency_series(raw,frequency)
unit="MCM" if metric_choice=="storage" else "metres"
minimum=model_minimums(frequency)["Statistical"]
c1,c2,c3,c4=st.columns(4)
c1.metric(f"{frequency_labels[frequency]} observations",f"{len(y):,}")
c2.metric("First usable period",y.index.min().strftime("%d %b %Y") if len(y) else "—")
c3.metric("Latest actual observation",observed.index.max().strftime("%d %b %Y") if len(observed) else "—")
age_days = int((pd.Timestamp.now().normalize() - observed.index.max().normalize()).days) if len(observed) else None
c4.metric("Short gaps interpolated",f"{interpolated:,}")
st.caption(f"Target: {metric_labels[metric_choice]}. Weekly/monthly/yearly values are the last genuine observation in each period. Empty periods are not forward-filled; only short internal gaps are interpolated.")
if age_days is not None and age_days > 90:
    st.warning(f"The latest source observation is {age_days} days old. This is a historical forecast from the last reported date, not a live estimate of current reservoir conditions.")
if missing_periods/max(len(observed.resample(ACTIVE_FREQ)),1)>0.25:
    st.warning("More than 25% of periods are missing. Interpret forecasts cautiously and inspect the coverage.")
if len(y)<minimum:
    st.warning(f"This series has {len(y)} usable {frequency} periods. Statistical models require at least {minimum} at this frequency.")
    st.stop()

st.subheader(f"2. Historical {metric_labels[metric_choice].lower()} trend")
history_fig=px.line(x=y.index,y=y.values,labels={"x":"Date","y":metric_labels[metric_choice]})
history_fig.update_traces(line_color="#176B70",line_width=2)
history_fig.update_layout(height=300,margin=dict(l=10,r=10,t=10,b=10))
st.plotly_chart(history_fig,use_container_width=True)

st.subheader("3. Compare forecasting approaches")
horizon=st.radio("Forecast horizon",options=frequency_config[frequency]["horizons"],horizontal=True,
 format_func=lambda v:f"{v} {frequency_config[frequency]['unit']}")
st.markdown("The six candidate models are Holt damped trend, SARIMA, Random Forest, XGBoost, LSTM and GRU. A model is evaluated only when the series has enough observations for that model family. All evaluated models use identical chronological test windows.")
if st.button("Run model comparison",type="primary"):
    with st.spinner("Training eligible models on common historical test windows..."):
        results=run_backtest(y,int(horizon),n_splits=3,frequency=frequency)
    st.session_state["comparison_results"]=results
    st.session_state["comparison_key"]=(selected,metric_choice,frequency,int(horizon),len(y),str(y.index.max()))
key=(selected,metric_choice,frequency,int(horizon),len(y),str(y.index.max()))
results=st.session_state.get("comparison_results")
if results is not None and st.session_state.get("comparison_key")==key and not results.empty:
    evaluated=results[results["Status"]=="Evaluated"].copy()
    if evaluated.empty:
        st.warning("No model completed all common test windows. The eligibility table explains which approaches need more observations.")
    else:
        family=evaluated.groupby("Approach",as_index=False).agg(**{"Mean RMSE":("RMSE","mean"),"Models evaluated":("Model","count")}).sort_values("Mean RMSE")
        best_family=family.iloc[0]
        best_model=evaluated.sort_values("RMSE").iloc[0]
        a,b=st.columns(2)
        a.metric("Lowest average family RMSE",best_family["Approach"],f"{best_family['Mean RMSE']:.3f} {unit}")
        b.metric("Best individual model",best_model["Model"],f"RMSE {best_model['RMSE']:.3f} {unit}")
        st.dataframe(family.round(3),hide_index=True,use_container_width=True)
        family_fig=px.bar(family,x="Approach",y="Mean RMSE",text_auto=".3f",title="Average RMSE by approach")
        family_fig.update_layout(height=300,margin=dict(l=10,r=10,t=45,b=10),showlegend=False)
        st.plotly_chart(family_fig,use_container_width=True)
        model_fig=px.bar(evaluated.sort_values("RMSE"),x="Model",y="RMSE",color="Approach",text_auto=".3f")
        model_fig.update_layout(height=340,margin=dict(l=10,r=10,t=15,b=10))
        st.plotly_chart(model_fig,use_container_width=True)
        st.info(f"For this reservoir, variable, frequency and horizon, {best_family['Approach']} has the lowest average RMSE. This result is limited to the selected series and test period.")
    st.dataframe(results.round(3),hide_index=True,use_container_width=True)
    with st.expander("How to interpret the metrics"):
        st.markdown(f"- **MAE ({unit}):** average absolute forecast error.\n- **RMSE ({unit}):** penalises large errors; used for ranking.\n- **sMAPE (%):** relative error; interpret cautiously near zero.\n- **Not eligible:** insufficient observations for that model family.")
elif results is None:
    st.caption("Run the comparison to populate model and approach rankings.")

st.subheader("4. Generate a forecast")
minimums=model_minimums(frequency)
eligible_names=[]
for name in MODEL_FUNCTIONS:
    category=next((group for group,names in MODEL_GROUPS.items() if name in names),"Other")
    if len(y)>=minimums[category]: eligible_names.append(name)
if not eligible_names:
    st.warning("No forecasting model meets the minimum data requirement for this series and frequency.")
else:
    forecast_model=st.selectbox("Forecasting model",eligible_names)
    if st.button("Generate forecast"):
        try:
            prediction=run_forecast(y,int(horizon),forecast_model)
            offset=pd.tseries.frequencies.to_offset(ACTIVE_FREQ)
            future=pd.date_range(y.index.max()+offset,periods=int(horizon),freq=ACTIVE_FREQ)
            forecast_frame=pd.DataFrame({"Date":future,f"Forecast ({unit})":prediction})
            forecast_fig=go.Figure()
            forecast_fig.add_trace(go.Scatter(x=y.index,y=y.values,name="Historical observations",line=dict(color="#123047",width=2)))
            forecast_fig.add_trace(go.Scatter(x=future,y=prediction,name=f"{forecast_model} forecast",line=dict(color="#078A83",width=3)))
            forecast_fig.update_layout(height=330,xaxis_title="Date",yaxis_title=metric_labels[metric_choice],margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(forecast_fig,use_container_width=True)
            st.dataframe(forecast_frame.round(3),hide_index=True,use_container_width=True)
        except Exception as exc:
            st.error(f"Forecast failed: {exc}")

st.divider()
st.caption("Sources: CWC reservoir observations distributed through NWDP, including its national snapshot and bundled historical resources. Storage (MCM) and water level (metres) are forecast separately. Lower-frequency values are genuine period-end observations, not synthetic daily data. Forecasts are academic estimates, not operational dam-release advice.")
