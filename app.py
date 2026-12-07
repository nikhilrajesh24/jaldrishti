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
<div class="hero"><h1>JalDrishti</h1><p>Comparing statistical, machine-learning and deep-learning approaches to reservoir storage forecasting</p></div>
""",unsafe_allow_html=True)

@st.cache_data(ttl=900,show_spinner=False)
def load_national_snapshot():
    path="data/india_reservoir_observations.csv.gz"
    if not os.path.exists(path):
        return pd.DataFrame()
    frame=pd.read_csv(path,low_memory=False,compression="gzip")
    required={"date","value","reservoir"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    frame["date"]=pd.to_datetime(frame["date"],errors="coerce").dt.floor("D")
    frame["value"]=pd.to_numeric(frame["value"],errors="coerce")
    if "metric" not in frame: frame["metric"]="unknown"
    if "unit" not in frame: frame["unit"]="not specified"
    if "state" not in frame: frame["state"]="Not specified"
    if "source_dataset" not in frame: frame["source_dataset"]="NWDP national catalogue"
    frame["metric"]=frame["metric"].fillna("unknown").astype(str).str.lower()
    frame["unit"]=frame["unit"].fillna("not specified").astype(str)
    frame["state"]=frame["state"].fillna("Not specified").astype(str)
    bcm=frame["metric"].eq("storage") & frame["unit"].str.upper().eq("BCM")
    frame.loc[bcm,"value"]*=1000
    frame.loc[bcm,"unit"]="MCM"
    frame=frame.dropna(subset=["date","value"])
    keys=["reservoir","state","date","metric","unit","source_dataset"]
    frame=frame.sort_values("date").drop_duplicates(keys,keep="last")
    return frame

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
    """Evaluate every model on exactly the same chronological test windows."""
    rows = []
    min_train = max(90, int(len(y) * 0.55))
    last_origin = len(y) - horizon
    if last_origin <= min_train:
        return pd.DataFrame()
    origins = sorted(set(np.linspace(min_train, last_origin, num=min(n_splits, last_origin-min_train+1), dtype=int)))
    for model_name, fn in MODEL_FUNCTIONS.items():
        actual_all, pred_all, failures = [], [], 0
        for origin in origins:
            train = y.iloc[:origin]
            actual = y.iloc[origin:origin+horizon].to_numpy(dtype=float)
            try:
                pred = np.asarray(fn(train, horizon), dtype=float)
                if len(pred) != horizon or not np.isfinite(pred).all():
                    raise ValueError("Model returned invalid predictions")
                actual_all.extend(actual.tolist())
                pred_all.extend(pred.tolist())
            except Exception:
                failures += 1
        category = next((g for g, names in MODEL_GROUPS.items() if model_name in names), "Other")
        # A score is reported only when the model completed every common test window.
        if failures == 0 and len(actual_all) == len(origins) * horizon:
            actual_arr, pred_arr = np.asarray(actual_all), np.asarray(pred_all)
            mae = mean_absolute_error(actual_arr, pred_arr)
            rmse = float(np.sqrt(mean_squared_error(actual_arr, pred_arr)))
            denom = np.maximum((np.abs(actual_arr) + np.abs(pred_arr)) / 2, 1e-6)
            smape = float(np.mean(np.abs(actual_arr-pred_arr)/denom)*100)
            rows.append({"Approach":category,"Model":model_name,"Status":"Evaluated",
                         "Test windows":len(origins),"Failed windows":0,"Test points":len(actual_all),
                         "MAE (MCM)":mae,"RMSE (MCM)":rmse,"sMAPE (%)":smape})
        else:
            rows.append({"Approach":category,"Model":model_name,"Status":"Not evaluated",
                         "Test windows":0,"Failed windows":failures,"Test points":0,
                         "MAE (MCM)":np.nan,"RMSE (MCM)":np.nan,"sMAPE (%)":np.nan})
    return pd.DataFrame(rows).sort_values("RMSE (MCM)",na_position="last")

def run_forecast(y, horizon, model_name):
    return MODEL_FUNCTIONS[model_name](y, horizon)




data=load_national_snapshot()
if data.empty:
    st.error("The refreshed NWDP national reservoir dataset is not available in this app build.")
    st.stop()

storage=data[data["metric"].eq("storage")].copy()
if storage.empty:
    st.warning("No storage observations were found. Water-level observations are not converted into storage because that requires reservoir-specific elevation–storage curves.")
    st.stop()

storage["reservoir"]=storage["reservoir"].fillna("Unknown").astype(str)
storage["state"]=storage["state"].fillna("Not specified").astype(str)
storage["unit"]=storage["unit"].fillna("MCM").astype(str)
storage["_priority"]=storage["source_dataset"].astype(str)
storage=storage.sort_values(["date","_priority"])
storage=storage.drop_duplicates(["state","reservoir","date"],keep="last")
storage=storage.drop(columns="_priority")

st.subheader("1. Select a reservoir")
choices=sorted((storage["state"]+" · "+storage["reservoir"]).drop_duplicates().tolist())
selected=st.selectbox("Reservoir",choices)
state_name,reservoir_name=selected.split(" · ",1)
raw=storage[(storage["state"]==state_name)&(storage["reservoir"]==reservoir_name)].copy()
raw=raw.sort_values("date")
raw.loc[raw["unit"].str.upper().eq("BCM"),"value"]*=1000
daily=raw.groupby("date")["value"].last().sort_index()
daily.index=pd.DatetimeIndex(daily.index)
daily=daily.asfreq("D")
missing=int(daily.isna().sum())
filled=daily.interpolate(limit=3,limit_area="inside")
remaining=np.flatnonzero(filled.isna().to_numpy())
start=int(remaining[-1]+1) if len(remaining) else 0
y=filled.iloc[start:].dropna()
interpolated=int(daily.isna().sum()-filled.isna().sum())

c1,c2,c3,c4=st.columns(4)
c1.metric("Usable daily observations",f"{len(y):,}")
c2.metric("First usable date",y.index.min().strftime("%d %b %Y") if len(y) else "—")
c3.metric("Latest observation",daily.dropna().index.max().strftime("%d %b %Y") if daily.notna().any() else "—")
c4.metric("Short gaps interpolated",f"{interpolated:,}")
st.caption("Target: reservoir storage in million cubic metres (MCM). Duplicate readings are reduced to one daily value; BCM is converted to MCM. Only internal gaps of up to three days are interpolated. Water level is excluded.")
if missing/max(len(daily),1)>0.10:
    st.warning("More than 10% of calendar days are missing. Interpret model results cautiously.")
if len(y)<180:
    st.warning(f"This reservoir has {len(y)} usable daily observations. At least 180 are required for this comparison. Choose a reservoir with a longer continuous storage history.")
    st.stop()

st.subheader("2. Historical storage")
history_fig=px.line(x=y.index,y=y.values,labels={"x":"Date","y":"Storage (MCM)"})
history_fig.update_traces(line_color="#176B70",line_width=2)
history_fig.update_layout(height=300,margin=dict(l=10,r=10,t=10,b=10))
st.plotly_chart(history_fig,use_container_width=True)

st.subheader("3. Compare forecasting approaches")
horizon=st.radio("Forecast horizon",options=[7,14],horizontal=True,format_func=lambda v:f"{v} days")
st.markdown("""
The comparison contains six models grouped into three families:
- **Statistical:** Holt damped trend and SARIMA
- **Machine learning:** Random Forest and XGBoost
- **Deep learning:** LSTM and GRU

Each model is trained using past storage observations only. All models are tested at the same chronological forecast origins and for the same number of days. Lower MAE, RMSE and sMAPE indicate better accuracy.
""")
if st.button("Run the six-model comparison",type="primary"):
    with st.spinner("Training and evaluating all six models on common historical test windows..."):
        results=run_backtest(y,int(horizon),n_splits=3)
    st.session_state["comparison_results"]=results
    st.session_state["comparison_key"]=(selected,int(horizon),len(y),str(y.index.max()))

key=(selected,int(horizon),len(y),str(y.index.max()))
results=st.session_state.get("comparison_results")
if results is not None and st.session_state.get("comparison_key")==key and not results.empty:
    evaluated=results[results["Status"]=="Evaluated"].copy()
    if evaluated.empty:
        st.error("None of the six models completed all common test windows. No accuracy ranking is reported; see model status below.")
    else:
        family=evaluated.groupby("Approach",as_index=False).agg(**{"Mean RMSE (MCM)":("RMSE (MCM)","mean"),"Models evaluated":("Model","count")})
        family=family.sort_values("Mean RMSE (MCM)")
        best_family=family.iloc[0]
        best_model=evaluated.sort_values("RMSE (MCM)").iloc[0]
        a,b=st.columns(2)
        a.metric("Lowest average family RMSE",best_family["Approach"],f"{best_family['Mean RMSE (MCM)']:.2f} MCM")
        b.metric("Best individual model",best_model["Model"],f"RMSE {best_model['RMSE (MCM)']:.2f} MCM")
        st.markdown("**Approach-level comparison**")
        st.dataframe(family.round(3),hide_index=True,use_container_width=True)
        family_fig=px.bar(family,x="Approach",y="Mean RMSE (MCM)",text_auto=".2f",title="Average RMSE by approach")
        family_fig.update_layout(height=300,margin=dict(l=10,r=10,t=45,b=10),showlegend=False)
        st.plotly_chart(family_fig,use_container_width=True)
        st.markdown("**Model-level comparison**")
        model_fig=px.bar(evaluated.sort_values("RMSE (MCM)"),x="Model",y="RMSE (MCM)",color="Approach",text_auto=".2f")
        model_fig.update_layout(height=340,margin=dict(l=10,r=10,t=15,b=10))
        st.plotly_chart(model_fig,use_container_width=True)
        st.dataframe(results.round(3),hide_index=True,use_container_width=True)
        st.info(f"On this reservoir and {horizon}-day horizon, {best_family['Approach']} has the lowest average RMSE. This is a result for this series and test period—not proof that the family is universally superior.")
    with st.expander("How to interpret the metrics"):
        st.markdown("""
        - **MAE (MCM):** average absolute difference between forecast and actual storage. Easier to interpret in reservoir-volume units.
        - **RMSE (MCM):** similar to MAE but penalises large errors more heavily. Used for the primary ranking.
        - **sMAPE (%):** percentage error using a symmetric denominator; useful for scale-relative comparison, but can be unstable when storage is close to zero.
        - **Test windows:** number of historical forecast origins completed. A model is only scored if it succeeds on every common test window.
        """)
elif results is None:
    st.caption("Run the comparison to populate the model and approach rankings.")

st.subheader("4. Generate a short forecast")
forecast_model=st.selectbox("Model",list(MODEL_FUNCTIONS.keys()))
if st.button("Generate storage forecast"):
    try:
        prediction=run_forecast(y,int(horizon),forecast_model)
        future=pd.date_range(y.index.max()+pd.Timedelta(days=1),periods=int(horizon),freq="D")
        forecast_frame=pd.DataFrame({"Date":future,"Forecast storage (MCM)":prediction})
        forecast_fig=go.Figure()
        forecast_fig.add_trace(go.Scatter(x=y.index,y=y.values,name="Historical storage",line=dict(color="#123047",width=2)))
        forecast_fig.add_trace(go.Scatter(x=future,y=prediction,name=f"{forecast_model} forecast",line=dict(color="#078A83",width=3)))
        forecast_fig.update_layout(height=330,xaxis_title="Date",yaxis_title="Storage (MCM)",margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(forecast_fig,use_container_width=True)
        st.dataframe(forecast_frame.round(2),hide_index=True,use_container_width=True)
    except Exception as exc:
        st.error(f"Forecast failed: {exc}")

st.divider()
st.caption("Data: Central Water Commission datasets distributed through the National Water Data Portal (NWDP), using the automatically refreshed national snapshot. Coverage is limited to datasets successfully ingested; it is not a complete census of every Indian reservoir. Forecasts are academic estimates and must not be used for operational dam-release decisions.")
