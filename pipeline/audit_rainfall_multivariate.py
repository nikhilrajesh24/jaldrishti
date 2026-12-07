"""Test whether CWC rainfall adds out-of-sample value to reservoir forecasts.

All inputs are downloaded from CWC resources exposed by NWDP. Rainfall is
aggregated to a state-level station-average monthly total and is explicitly a
proxy, not catchment rainfall. Only lagged rainfall is used, so the predictor
is known at a one-month-ahead forecast origin. No future/test-month rainfall
enters the feature set.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "rainfall_multivariate_audit.json"
RAIN_OUT = DATA / "cwc_rainfall_daily.csv.gz"
HEADERS = {"User-Agent": "JalDrishti/1.0 academic research"}
RESOURCES = {
    "Madhya Pradesh": [
        "https://nwdp.nwic.gov.in/dataset/792f0818-bedf-42ab-a119-dc7002ceb312/resource/6424cf01-6bb2-4c37-9d71-ffe5f6242d6f/download/rainfall_tel_hr_cwc_mp_2021_2025.csv",
        "https://nwdp.nwic.gov.in/dataset/792f0818-bedf-42ab-a119-dc7002ceb312/resource/f21a55eb-7fea-4ad8-b93c-40d54c2e7305/download/rainfall_tel_hr_cwc_mp_1991_2020.csv",
    ],
    "Odisha": [
        "https://nwdp.nwic.gov.in/dataset/792f0818-bedf-42ab-a119-dc7002ceb312/resource/0c76f560-9cff-4197-8d1e-bcc603583c2d/download/rainfall_tel_hr_cwc_od_2021_2025.csv",
        "https://nwdp.nwic.gov.in/dataset/792f0818-bedf-42ab-a119-dc7002ceb312/resource/f7f9346d-c2f8-43b0-a7e4-f30070516d17/download/rainfall_tel_hr_cwc_od_1991_2020.csv",
    ],
}


def normalise(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def choose_column(columns, exact, contains):
    lookup = {normalise(c): c for c in columns}
    for candidate in exact:
        if candidate in lookup:
            return lookup[candidate]
    for candidate in contains:
        for key, original in lookup.items():
            if candidate in key:
                return original
    return None


def read_rainfall():
    session = requests.Session()
    session.headers.update(HEADERS)
    parts, resource_log = [], []
    for state, urls in RESOURCES.items():
        for url in urls:
            try:
                response = session.get(url, timeout=90)
                response.raise_for_status()
                from io import BytesIO
                frame = pd.read_csv(BytesIO(response.content), low_memory=False)
                date_col = choose_column(frame.columns,
                    ["date", "timestamp", "datetime", "data acquisition time"],
                    ["date", "timestamp", "datetime", "time"])
                rain_col = choose_column(frame.columns,
                    ["rainfall", "rainfall mm", "rainfall value"],
                    ["rainfall", "precipitation"])
                station_col = choose_column(frame.columns,
                    ["station", "station name", "rain gauge", "site name"],
                    ["station", "gauge", "site"])
                if not date_col or not rain_col:
                    raise ValueError("Could not identify date/rainfall columns: " + str(list(frame.columns)))
                clean = pd.DataFrame({
                    "date": pd.to_datetime(frame[date_col], errors="coerce", dayfirst=True),
                    "rainfall_mm": pd.to_numeric(frame[rain_col].astype(str).str.replace(",", "", regex=False), errors="coerce"),
                    "station": frame[station_col].astype(str).str.strip() if station_col else "Unidentified station",
                    "state": state,
                    "source_url": url,
                }).dropna(subset=["date", "rainfall_mm"])
                clean = clean[clean["rainfall_mm"] >= 0]
                if clean.empty:
                    raise ValueError("Resource downloaded but contained no valid rainfall rows")
                parts.append(clean)
                resource_log.append({"state": state, "url": url, "rows": len(clean), "status": "loaded"})
            except Exception as exc:
                resource_log.append({"state": state, "url": url, "status": "failed", "error": str(exc)[:300]})
    if not parts:
        raise RuntimeError("No NWDP CWC rainfall resources could be parsed. See resource log.")
    rainfall = pd.concat(parts, ignore_index=True)
    rainfall["date"] = rainfall["date"].dt.floor("D")
    # Preserve station observations; the modelling proxy is the mean of station totals.
    rainfall = rainfall.groupby(["state", "station", "date"], as_index=False)["rainfall_mm"].sum()
    rainfall.to_csv(RAIN_OUT, index=False, compression="gzip")
    return rainfall, resource_log


def load_reservoir_targets():
    parts = []
    snapshot_diagnostics = {"snapshot_present": False, "snapshot_rows": 0, "snapshot_matching_rows": 0, "snapshot_states": [], "snapshot_metrics": []}
    # Include the national NWDP snapshot as well as the bundled long-history
    # files. The earlier experiment only loaded the two bundled files, which
    # reduced the target sample to two reservoir series.
    snapshot = DATA / "india_reservoir_observations.csv.gz"
    if snapshot.exists():
        snapshot_diagnostics["snapshot_present"] = True
        national = pd.read_csv(snapshot, low_memory=False, compression="gzip")
        snapshot_diagnostics["snapshot_rows"] = int(len(national))
        required = {"date", "value", "reservoir"}
        if required.issubset(national.columns):
            for col, default in [("metric", "unknown"), ("state", "Not specified")]:
                if col not in national:
                    national[col] = default
            national["date"] = pd.to_datetime(national["date"], errors="coerce", dayfirst=True)
            national["value"] = pd.to_numeric(national["value"], errors="coerce")
            national["state"] = national["state"].astype(str).str.strip().replace({"23": "Madhya Pradesh", "21": "Odisha"})
            national["metric"] = national["metric"].astype(str).str.lower().str.strip()
            snapshot_diagnostics["snapshot_states"] = sorted(national["state"].dropna().unique().tolist())[:40]
            snapshot_diagnostics["snapshot_metrics"] = sorted(national["metric"].dropna().unique().tolist())[:40]
            national = national[
                national["state"].isin(["Madhya Pradesh", "Odisha"])
                & national["metric"].str.contains("storage|level", regex=True, na=False)
            ].dropna(subset=["date", "value"])
            snapshot_diagnostics["snapshot_matching_rows"] = int(len(national))
            if not national.empty:
                national["metric"] = np.where(national["metric"].str.contains("level"), "level", "storage")
                parts.append(national[["date", "reservoir", "value", "metric", "state"]])

    files = [
        (DATA / "reservior_storage_manual_daily_cwc_od_1970_2025.csv", "storage", "Odisha"),
        (DATA / "reservior_water_level_manual_daily_cwc_mp_1970_2025.csv", "level", "Madhya Pradesh"),
    ]
    for path, metric, state in files:
        if not path.exists():
            continue
        raw = pd.read_csv(path, low_memory=False)
        date_col = choose_column(raw.columns, ["data acquisition time", "date", "timestamp"], ["data acquisition time", "date", "timestamp"])
        station_col = choose_column(raw.columns, ["station", "reservoir", "reservoir name"], ["station", "reservoir"])
        value_col = choose_column(raw.columns, ["storage", "water level"], ["storage", "water level"])
        if not date_col or not station_col or not value_col:
            continue
        clean = pd.DataFrame({
            "date": pd.to_datetime(raw[date_col], errors="coerce", dayfirst=True),
            "reservoir": raw[station_col].astype(str).str.strip(),
            "value": pd.to_numeric(raw[value_col].astype(str).str.replace(",", "", regex=False), errors="coerce"),
            "metric": metric, "state": state,
        }).dropna(subset=["date", "value"])
        parts.append(clean)
    if not parts:
        raise RuntimeError("No national or bundled CWC reservoir observations could be parsed.")
    targets = pd.concat(parts, ignore_index=True)
    # Prefer bundled historical rows where the national snapshot repeats them.
    targets = targets.drop_duplicates(["date", "reservoir", "metric", "state"], keep="last")
    targets.attrs["snapshot_diagnostics"] = snapshot_diagnostics
    return targets


def feature_frame(target, monthly_rain):
    frame = pd.DataFrame({"y": target}).sort_index()
    frame["rain_lag_1"] = monthly_rain.shift(1)
    frame["rain_sum_previous_3m"] = monthly_rain.shift(1).rolling(3, min_periods=3).sum()
    for lag in (1, 2, 3, 6, 12):
        frame[f"target_lag_{lag}"] = frame["y"].shift(lag)
    frame["target_roll_mean_3"] = frame["y"].shift(1).rolling(3).mean()
    frame["month_sin"] = np.sin(2 * np.pi * frame.index.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame.index.month / 12)
    return frame.replace([np.inf, -np.inf], np.nan)


def score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "sMAPE_pct": float(np.mean(np.abs(actual - predicted) /
            np.maximum((np.abs(actual) + np.abs(predicted)) / 2, 1e-8)) * 100),
    }


def evaluate_series(group, rainfall_monthly):
    # Last genuine reservoir observation in each month (a stock measure).
    target = group.set_index("date")["value"].sort_index().resample("M").last()
    target = target.dropna()
    if target.empty:
        return None
    rain = rainfall_monthly.reindex(target.index)
    data = feature_frame(target, rain)
    rainfall_overlap_months = int(rain.notna().sum())
    complete_rainfall_feature_months = int(data[["rain_lag_1", "rain_sum_previous_3m"]].notna().all(axis=1).sum())
    feature_cols = [c for c in data.columns if c != "y"]
    # Paired rows are restricted to the rainfall/target overlap.
    paired = data.dropna(subset=feature_cols + ["y"])
    if len(paired) < 36:
        return {"state": group["state"].iloc[0], "reservoir": group["reservoir"].iloc[0],
                "metric": group["metric"].iloc[0], "paired_months": len(paired), "target_months": int(len(target)),
                "months_with_rainfall_observation": rainfall_overlap_months,
                "months_with_complete_lagged_rainfall_features": complete_rainfall_feature_months,
                "status": "insufficient paired history (minimum 36 months); missing rainfall months were not imputed"}
    # Monthly one-step-ahead expanding-window evaluation. At each origin,
    # target and rainfall lags are available; the current month's rainfall is not.
    first_test = max(24, int(len(paired) * 0.65))
    origins = range(first_test, len(paired))
    y_true, pred_uni, pred_multi = [], [], []
    uni_cols = [c for c in feature_cols if not c.startswith("rain_")]
    for origin in origins:
        train = paired.iloc[:origin]
        test = paired.iloc[[origin]]
        if len(train) < 24:
            continue
        model_uni = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
        model_multi = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
        model_uni.fit(train[uni_cols], train["y"])
        model_multi.fit(train[feature_cols], train["y"])
        y_true.append(float(test["y"].iloc[0]))
        pred_uni.append(float(model_uni.predict(test[uni_cols])[0]))
        pred_multi.append(float(model_multi.predict(test[feature_cols])[0]))
    if len(y_true) < 6:
        return {"state": group["state"].iloc[0], "reservoir": group["reservoir"].iloc[0],
                "metric": group["metric"].iloc[0], "paired_months": len(paired), "target_months": int(len(target)),
                "months_with_rainfall_observation": rainfall_overlap_months,
                "months_with_complete_lagged_rainfall_features": complete_rainfall_feature_months,
                "status": "insufficient test observations"}
    base, augmented = score(y_true, pred_uni), score(y_true, pred_multi)
    return {
        "state": group["state"].iloc[0], "reservoir": group["reservoir"].iloc[0],
        "metric": group["metric"].iloc[0], "paired_months": len(paired), "target_months": int(len(target)),
        "months_with_rainfall_observation": rainfall_overlap_months,
        "months_with_complete_lagged_rainfall_features": complete_rainfall_feature_months,
        "test_months": len(y_true), "status": "evaluated",
        "univariate_random_forest": base, "rainfall_augmented_random_forest": augmented,
        "rmse_change_pct": round(100 * (augmented["RMSE"] - base["RMSE"]) / max(base["RMSE"], 1e-8), 2),
        "rainfall_proxy": "state-level mean of CWC station monthly rainfall totals; not catchment rainfall",
    }


def main():
    rainfall, resource_log = read_rainfall()
    # Mean monthly total across CWC rainfall stations within the same state.
    rainfall["month"] = rainfall["date"].dt.to_period("M").dt.to_timestamp("M")
    monthly = rainfall.groupby(["state", "station", "month"])["rainfall_mm"].sum().groupby(["state", "month"]).mean()
    targets = load_reservoir_targets()
    results = []
    for (state, reservoir, metric), group in targets.groupby(["state", "reservoir", "metric"]):
        state_rain = monthly.xs(state, level="state") if state in monthly.index.get_level_values("state") else pd.Series(dtype=float)
        item = evaluate_series(group, state_rain)
        if item:
            results.append(item)
    evaluated = [r for r in results if r.get("status") == "evaluated"]
    summary = {
        "status": "success" if evaluated else "no_evaluable_overlapping_series",
        "data_source": "CWC resources distributed through NWDP only",
        "rainfall_resources": resource_log,
        "rainfall_rows": int(len(rainfall)),
        "rainfall_states": sorted(rainfall["state"].unique().tolist()),
        "reservoir_series_tested": len(results),
        "target_snapshot_diagnostics": targets.attrs.get("snapshot_diagnostics", {}),
        "series_with_at_least_36_paired_months": len(evaluated),
        "method": "Monthly one-step-ahead expanding-window comparison; Random Forest baseline versus same model with lagged rainfall features; no contemporaneous/future rainfall leakage.",
        "series_results": results,
        "interpretation": "A negative rmse_change_pct means rainfall features improved RMSE. State-average rainfall is a proxy and does not establish catchment-level hydrological linkage.",
    }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "series_results"}, indent=2))
    print("Series results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
