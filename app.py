import os
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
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
<div class="hero"><h1>JalDrishti</h1><p>Weekly and monthly reservoir water-level forecasting</p></div>
""",unsafe_allow_html=True)

STATE_CODE_MAP = {"2":"Himachal Pradesh","3":"Punjab","5":"Uttarakhand","6":"Haryana","11":"Sikkim","19":"West Bengal","20":"Jharkhand","21":"Odisha","23":"Madhya Pradesh","24":"Gujarat","27":"Maharashtra","28":"Andhra Pradesh","29":"Karnataka","30":"Goa","32":"Kerala","33":"Tamil Nadu","36":"Telangana"}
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
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError("XGBoost runtime is not installed. Install requirements.txt and restart the app.") from exc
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
    X_raw, target_raw = [], []
    for i in range(lookback, len(values)):
        X_raw.append(values[i-lookback:i])
        # Predict the next-period change; adding it to the latest level makes recursive forecasts more stable.
        target_raw.append(values[i] - values[i-1])
    split=max(1,int(len(X_raw)*0.85))
    # Fit scaling only on the inner training segment; do not let the early-stopping
    # validation tail influence preprocessing statistics.
    scale_cutoff=min(len(values),lookback+split)
    mean=float(np.mean(values[:scale_cutoff]))
    scale=float(np.std(values[:scale_cutoff])) or 1.0
    z=(values-mean)/scale
    X=np.asarray([(window-mean)/scale for window in X_raw],dtype=float)
    target=np.asarray(target_raw,dtype=float)/scale
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)
    y_t = torch.tensor(target, dtype=torch.float32).unsqueeze(-1)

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
    optimizer = torch.optim.Adam(net.parameters(), lr=0.008, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    X_train,y_train=X_t[:split],y_t[:split]
    X_val,y_val=X_t[split:],y_t[split:]
    if len(X_val)==0:
        X_val,y_val=X_train[-1:],y_train[-1:]
    best_state=None
    best_val=float("inf")
    patience=10
    stale=0
    for _ in range(100):
        net.train()
        optimizer.zero_grad()
        loss=loss_fn(net(X_train),y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss=float(loss_fn(net(X_val),y_val).item())
        if val_loss < best_val-1e-6:
            best_val=val_loss
            best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
            stale=0
        else:
            stale+=1
        if stale>=patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)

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


def forecast_naive(y, horizon):
    return np.repeat(float(y.iloc[-1]), horizon)


def forecast_seasonal_naive(y, horizon):
    period = ACTIVE_SEASONAL_PERIOD
    if len(y) < 2 * period:
        raise ValueError(f"Seasonal naïve requires at least {2 * period} observations.")
    pattern = np.asarray(y.iloc[-period:], dtype=float)
    return np.resize(pattern, horizon)


MODEL_GROUPS = {
    "Baseline": ["Naïve", "Seasonal naïve"],
    "Statistical": ["Holt damped trend", "SARIMA (annual seasonality when supported)"],
    "Machine learning": ["Random Forest", "XGBoost"],
    "Deep learning": ["LSTM", "GRU"],
}
MODEL_FUNCTIONS = {
    "Naïve": forecast_naive,
    "Seasonal naïve": forecast_seasonal_naive,
    "Holt damped trend": forecast_ets,
    "SARIMA (annual seasonality when supported)": forecast_sarima,
    "Random Forest": forecast_rf,
    "XGBoost": forecast_xgboost,
    "LSTM": forecast_lstm,
    "GRU": forecast_gru,
}


def model_minimums(frequency):
    return {
        "weekly":{"Baseline":2,"Statistical":26,"Machine learning":52,"Deep learning":104},
        "monthly":{"Baseline":2,"Statistical":18,"Machine learning":36,"Deep learning":60},
    }[frequency]


def _score(actual, predicted):
    actual=np.asarray(actual,dtype=float)
    predicted=np.asarray(predicted,dtype=float)
    mae=float(mean_absolute_error(actual,predicted))
    rmse=float(np.sqrt(mean_squared_error(actual,predicted)))
    denom=np.maximum((np.abs(actual)+np.abs(predicted))/2,1e-6)
    smape=float(np.mean(np.abs(actual-predicted)/denom)*100)
    return mae,rmse,smape


def run_backtest(y,horizon,n_splits=4,frequency="monthly"):
    """Expanding-window validation plus a final 20% rolling-origin test.

    The final test segment is never used to choose model settings. During the
    final segment, observed values are revealed between forecast blocks, as in
    a real rolling-origin evaluation.
    """
    rows=[]
    y=y.astype(float).sort_index()
    minimums=model_minimums(frequency)
    category_for={name:group for group,names in MODEL_GROUPS.items() for name in names}
    lookback=min(21,max(4,len(y)//5))
    test_size=max(int(np.ceil(len(y)*0.20)),int(horizon))
    development=y.iloc[:-test_size]
    final_test=y.iloc[-test_size:]
    train_min={
        "Baseline":max((2*ACTIVE_SEASONAL_PERIOD if len(development)>=2*ACTIVE_SEASONAL_PERIOD else 2),horizon+2),
        "Statistical":max(12,horizon+8),
        "Machine learning":max(max(ACTIVE_LAGS)+25,horizon+12),
        "Deep learning":max(lookback+25,horizon+12),
    }
    eligible_categories={c for c,n in minimums.items() if len(development)>=n}
    min_train=max([train_min[c] for c in eligible_categories],default=8)
    last_origin=len(development)-horizon
    origins=(sorted(set(np.linspace(min_train,last_origin,
             num=min(n_splits,max(0,last_origin-min_train+1)),dtype=int)))
             if last_origin>=min_train else [])

    for model_name,fn in MODEL_FUNCTIONS.items():
        category=category_for[model_name]
        required=minimums[category]
        if model_name=="Seasonal naïve":
            required=max(required,2*ACTIVE_SEASONAL_PERIOD)
        base={"Approach":category,"Model":model_name,"Validation windows":0,
              "Test points":0,"Validation RMSE":np.nan,"Test RMSE":np.nan,
              "MAE":np.nan,"sMAPE (%)":np.nan}
        if len(development)<required:
            base["Status"]=f"Not eligible: development period needs {required} observations"
            rows.append(base); continue
        if not origins:
            base["Status"]="Insufficient history for separate validation and test periods"
            rows.append(base); continue

        val_actual,val_pred=[],[]
        val_failed=False
        for origin in origins:
            train=y.iloc[:origin]
            actual=development.iloc[origin:origin+horizon].to_numpy(dtype=float)
            try:
                pred=np.asarray(fn(train,horizon),dtype=float)
                if len(pred)!=len(actual) or not np.isfinite(pred).all():
                    raise ValueError("Invalid validation predictions")
                val_actual.extend(actual.tolist()); val_pred.extend(pred.tolist())
            except Exception:
                val_failed=True
                break
        if val_failed or not val_actual:
            base["Status"]="Validation failed"
            rows.append(base); continue

        test_actual,test_pred=[],[]
        history=development.copy()
        failed=False
        for start in range(0,len(final_test),int(horizon)):
            actual=final_test.iloc[start:start+int(horizon)].to_numpy(dtype=float)
            try:
                pred=np.asarray(fn(history,len(actual)),dtype=float)
                if len(pred)!=len(actual) or not np.isfinite(pred).all():
                    raise ValueError("Invalid final-test predictions")
                test_actual.extend(actual.tolist()); test_pred.extend(pred.tolist())
                history=pd.concat([history,final_test.iloc[start:start+len(actual)]])
            except Exception:
                failed=True
                break
        if failed or not test_actual:
            base["Status"]="Final test failed"
            rows.append(base); continue

        _,val_rmse,_=_score(val_actual,val_pred)
        mae,test_rmse,smape=_score(test_actual,test_pred)
        base.update({"Status":"Evaluated","Validation windows":len(origins),
                     "Test points":len(test_actual),"Validation RMSE":val_rmse,
                     "Test RMSE":test_rmse,"MAE":mae,"sMAPE (%)":smape})
        rows.append(base)
    return pd.DataFrame(rows).sort_values("Validation RMSE",na_position="last")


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

metric_labels={"level":"Water level (metres)"}
metric_choice="level"
# Reject future-dated observations before computing coverage or training models.
today=pd.Timestamp.now().normalize()
data["date"]=pd.to_datetime(data["date"],errors="coerce")
data["value"]=pd.to_numeric(data["value"],errors="coerce")
data=data.dropna(subset=["date","value"])
future_rows=int((data["date"].dt.normalize()>today).sum())
data=data[data["date"].dt.normalize()<=today].copy()
series_data=data[data["metric"].eq("level")].copy()
series_data=series_data[~series_data["state"].astype(str).str.lower().isin(["", "nan", "unknown", "not specified", "reservoir"])]
frequency_labels={"weekly":"Weekly","monthly":"Monthly"}
frequency_config={
 "weekly":{"freq":"W-SUN","seasonal":52,"lags":[1,2,3,4,8,13],"windows":[4,8,13],"horizons":[4,8,12],"interpolate":1,"unit":"weeks"},
 "monthly":{"freq":pd.offsets.MonthEnd(),"seasonal":12,"lags":[1,2,3,6,12],"windows":[3,6,12],"horizons":[3,6,12],"interpolate":1,"unit":"months"},
}
frequency=st.selectbox("Forecast frequency",list(frequency_labels),index=1,format_func=lambda v:frequency_labels[v],key="shared_forecast_frequency")
ACTIVE_FREQ=frequency_config[frequency]["freq"]
ACTIVE_SEASONAL_PERIOD=frequency_config[frequency]["seasonal"]
ACTIVE_LAGS=frequency_config[frequency]["lags"]
ACTIVE_WINDOWS=frequency_config[frequency]["windows"]

# Data-quality gate: only current, reasonably dense series with no very long gaps.
def assess_series_quality(frame):
    rows=[]
    for (state,reservoir),group in frame.groupby(["state","reservoir"]):
        daily=group.groupby("date")["value"].last().sort_index()
        if daily.empty:
            continue
        first,last=daily.index.min(),daily.index.max()
        age=int((today-last.normalize()).days)
        span=max(1,(last-first).days+1)
        density=len(daily)/span
        gaps=daily.index.to_series().diff().dt.days.dropna()
        max_gap=int(gaps.max()) if not gaps.empty else 0
        rows.append({"State":str(state),"Reservoir":str(reservoir),
                     "First observation":first.strftime("%Y-%m-%d"),
                     "Latest observation":last.strftime("%Y-%m-%d"),
                     "Observations":int(len(daily)),
                     "Daily density":round(float(density),3),
                     "Maximum gap (days)":max_gap,
                     "Latest age (days)":age,
                     "Eligible":bool(age<=14 and density>=0.60 and max_gap<=90)})
    return pd.DataFrame(rows)

quality=assess_series_quality(series_data)
if quality.empty:
    st.error("No water-level series are available in the current snapshot.")
    st.stop()
eligible_quality=quality[quality["Eligible"]].copy()
eligible_states=sorted(eligible_quality["State"].unique().tolist())
st.subheader("1. Data coverage and eligibility")
m1,m2,m3=st.columns(3)
m1.metric("States passing data-quality checks",len(eligible_states))
m2.metric("Eligible reservoir series",len(eligible_quality))
m3.metric("Future-dated rows excluded",future_rows)
st.caption("Eligibility requires a latest observation within 14 days, at least 60% daily observation density, and no gap longer than 90 days. Future-dated observations are excluded. These are project screening rules, not official CWC quality ratings.")
if len(eligible_states)<2:
    st.error(f"Only {len(eligible_states)} state(s) pass the data-quality gate: {', '.join(eligible_states) or 'none'}. The project does not currently meet the multi-state requirement. Do not present this as a multi-state forecasting application.")
    st.dataframe(quality.sort_values(["Eligible","State","Reservoir"],ascending=[False,True,True]),hide_index=True,use_container_width=True)
    st.stop()
st.success("Multi-state water-level coverage is available in: "+", ".join(eligible_states))
st.dataframe(eligible_quality.sort_values(["State","Reservoir"]),hide_index=True,use_container_width=True)
with st.expander("View excluded series and reasons"):
    st.dataframe(quality[~quality["Eligible"]].sort_values(["State","Reservoir"]),hide_index=True,use_container_width=True)

eligible_keys=set(zip(eligible_quality["State"],eligible_quality["Reservoir"]))
series_index=pd.MultiIndex.from_frame(series_data[["state","reservoir"]].astype(str))
series_data=series_data.loc[series_index.isin(eligible_keys)].copy()
frequency_labels={"weekly":"Weekly","monthly":"Monthly"}
frequency_config={
 "weekly":{"freq":"W-SUN","seasonal":52,"lags":[1,2,3,4,8,13],"windows":[4,8,13],"horizons":[4,8,12],"interpolate":1,"unit":"weeks"},
 "monthly":{"freq":pd.offsets.MonthEnd(),"seasonal":12,"lags":[1,2,3,6,12],"windows":[3,6,12],"horizons":[3,6,12],"interpolate":1,"unit":"months"},
}
frequency=st.selectbox("Forecast frequency",list(frequency_labels),index=1,format_func=lambda v:frequency_labels[v],key="shared_forecast_frequency")
ACTIVE_FREQ=frequency_config[frequency]["freq"]
ACTIVE_SEASONAL_PERIOD=frequency_config[frequency]["seasonal"]
ACTIVE_LAGS=frequency_config[frequency]["lags"]
ACTIVE_WINDOWS=frequency_config[frequency]["windows"]

st.subheader("1. Select reservoir")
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
unit="metres"
minimum=model_minimums(frequency)["Statistical"]
c1,c2,c3,c4=st.columns(4)
c1.metric(f"{frequency_labels[frequency]} observations",f"{len(y):,}")
c2.metric("First usable period",y.index.min().strftime("%d %b %Y") if len(y) else "—")
c3.metric("Latest actual observation",observed.index.max().strftime("%d %b %Y") if len(observed) else "—")
age_days = int((pd.Timestamp.now().normalize() - observed.index.max().normalize()).days) if len(observed) else None
c4.metric("Short gaps interpolated",f"{interpolated:,}")
st.caption(f"Target: water level in metres. Weekly/monthly values are the last genuine observation in each period. Empty periods are not forward-filled; only one-period internal gaps are interpolated.")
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
st.markdown("Models are compared using expanding-window validation on the first 80% of the series and a final chronological test period (the last 20%). Models are compared on identical expanding-window validation origins. The best approach/model is selected using validation RMSE; a separate final 20% rolling-origin test estimates generalisation. Hyperparameters are pre-specified for this project rather than tuned against the test set. Naïve benchmarks are included.")
if st.button("Run model comparison",type="primary"):
    with st.spinner("Training eligible models on common historical test windows..."):
        results=run_backtest(y,int(horizon),n_splits=4,frequency=frequency)
    st.session_state["comparison_results"]=results
    st.session_state["comparison_key"]=(selected,metric_choice,frequency,int(horizon),len(y),str(y.index.max()))
key=(selected,metric_choice,frequency,int(horizon),len(y),str(y.index.max()))
results=st.session_state.get("comparison_results")
if results is not None and st.session_state.get("comparison_key")==key and not results.empty:
    evaluated=results[results["Status"]=="Evaluated"].copy()
    if evaluated.empty:
        st.warning("No model completed all common test windows. The eligibility table explains which approaches need more observations.")
    else:
        family=evaluated.groupby("Approach",as_index=False).agg(
            **{"Mean Validation RMSE":("Validation RMSE","mean"),
               "Mean Final-test RMSE":("Test RMSE","mean"),
               "Models evaluated":("Model","count")}
        ).sort_values("Mean Validation RMSE")
        best_family=family.iloc[0]
        best_model=evaluated.sort_values("Validation RMSE").iloc[0]
        a,b=st.columns(2)
        a.metric("Selected approach (validation)",best_family["Approach"],f"Validation RMSE {best_family['Mean Validation RMSE']:.3f} {unit}")
        b.metric("Selected model (validation)",best_model["Model"],f"Final-test RMSE {best_model['Test RMSE']:.3f} {unit}")
        st.dataframe(family.round(3),hide_index=True,use_container_width=True)
        family_fig=px.bar(family,x="Approach",y="Mean Validation RMSE",text_auto=".3f",title="Approach selection using validation RMSE")
        family_fig.update_layout(height=300,margin=dict(l=10,r=10,t=45,b=10),showlegend=False)
        st.plotly_chart(family_fig,use_container_width=True)
        model_fig=px.bar(evaluated.sort_values("Test RMSE"),x="Model",y="Test RMSE",color="Approach",text_auto=".3f",title="Final-test performance (reported, not used for selection)")
        model_fig.update_layout(height=340,margin=dict(l=10,r=10,t=15,b=10))
        st.plotly_chart(model_fig,use_container_width=True)
        st.info(f"Validation selects {best_family['Approach']} and {best_model['Model']}. The final chronological test RMSE is reported separately as an estimate of generalisation; it is not used to select the winner.")
    st.dataframe(results.round(3),hide_index=True,use_container_width=True)
    with st.expander("How to interpret the metrics"):
        st.markdown(f"- **Validation RMSE ({unit}):** average error across expanding-window validation folds; used to assess model stability.\n- **Test RMSE ({unit}):** error on the final chronological period, kept out of model selection.\n- **MAE ({unit}):** average absolute error. **sMAPE (%):** relative error; interpret cautiously near zero.\n- The final test is evaluated in rolling-origin blocks; actual observations become available between blocks, but are never used to tune model settings.")
elif results is None:
    st.caption("Run the comparison to populate model and approach rankings.")

st.subheader("4. Generate a forecast")
minimums=model_minimums(frequency)
eligible_names=[]
for name in MODEL_FUNCTIONS:
    category=next((group for group,names in MODEL_GROUPS.items() if name in names),"Other")
    if len(y)>=minimums[category] and (name!="Seasonal naïve" or len(y)>=2*ACTIVE_SEASONAL_PERIOD): eligible_names.append(name)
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
st.caption("Sources: CWC and state-agency reservoir observations distributed through NWDP. This application forecasts water level only; storage and discharge are excluded. Weekly/monthly values are last observed levels within each period. Forecasts are academic estimates, not operational dam-release advice.")
