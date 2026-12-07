"""Audit JalDrishti reservoir coverage at daily, weekly, monthly and annual frequencies.

This is a read-only diagnostic: it does not modify source observations or fill missing
periods. For storage/level (stock) measurements, lower-frequency values use the last
observed reading in each period, never a sum. It reports both source-observation counts
and non-empty period counts so aggregation is not mistaken for new information.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "frequency_coverage_audit.json"

SOURCES = [
    DATA / "india_reservoir_observations.csv.gz",
    DATA / "national_reservoir_weekly.csv",
    DATA / "reservior_storage_manual_daily_cwc_od_1970_2025.csv",
    DATA / "reservior_water_level_manual_daily_cwc_mp_1970_2025.csv",
]
FREQUENCIES = {
    "daily": ("D", 180),
    "weekly": ("W-SUN", 52),
    "monthly": (pd.offsets.MonthEnd(), 24),
    "yearly": (pd.offsets.YearEnd(), 8),
}


def load_source(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, low_memory=False, compression="gzip" if path.suffix == ".gz" else None)
    lower = {str(c).strip().lower(): c for c in frame.columns}

    # CWC RSMS weekly bulletin provides storage (MCM) and level (metres)
    # as separate measures in the same reservoir/date row.
    if {"report_date", "reservoir", "storage_mcm"}.issubset(lower):
        date_col = lower["report_date"]
        name_col = lower["reservoir"]
        state_col = lower.get("state")
        pieces = []
        for value_name, metric, unit in [("storage_mcm", "storage", "MCM"), ("water_level_m", "level", "metres")]:
            if value_name not in lower:
                continue
            pieces.append(pd.DataFrame({
                "date": pd.to_datetime(frame[date_col], errors="coerce", dayfirst=True),
                "reservoir": frame[name_col].astype(str).str.strip(),
                "state": frame[state_col].astype(str).str.strip() if state_col else "Not specified",
                "metric": metric,
                "unit": unit,
                "value": pd.to_numeric(frame[lower[value_name]], errors="coerce"),
                "source_file": path.name,
            }))
        if pieces:
            out = pd.concat(pieces, ignore_index=True).dropna(subset=["date", "value"])
            return out[out["reservoir"].ne("") & out["reservoir"].ne("nan")]

    def pick(*names):
        for name in names:
            if name in lower:
                return lower[name]
        for name in names:
            for key, original in lower.items():
                if name in key:
                    return original
        return None

    date_col = pick("date", "timestamp", "observation date", "datetime", "data acquisition time")
    name_col = pick("reservoir name", "station name", "station", "reservoir", "dam name", "site name")
    value_col = pick("value", "manual daily reservoir storage", "reservoir storage", "live storage",
                     "storage mcm", "storage bcm", "manual daily reservoir water level",
                     "reservoir water level", "water level", "level")
    if not (date_col and name_col and value_col):
        return pd.DataFrame()

    metric_col = pick("metric")
    state_col = pick("state", "state name")
    unit_col = pick("unit")
    out = pd.DataFrame({
        "date": pd.to_datetime(frame[date_col], errors="coerce", dayfirst=True),
        "reservoir": frame[name_col].astype(str).str.strip(),
        "state": frame[state_col].astype(str).str.strip() if state_col else "Not specified",
        "metric": frame[metric_col].astype(str).str.lower() if metric_col else (
            "storage" if "storage" in str(value_col).lower() else "level"
        ),
        "unit": frame[unit_col].astype(str) if unit_col else "not specified",
        "value": pd.to_numeric(frame[value_col].astype(str).str.replace(",", "", regex=False), errors="coerce"),
        "source_file": path.name,
    })
    out = out.dropna(subset=["date", "value"])
    out = out[out["reservoir"].ne("") & out["reservoir"].ne("nan")]
    return out


def summarise(group: pd.DataFrame) -> dict:
    # Keep one value per actual calendar day; do not interpolate or forward-fill.
    daily = group.sort_values("date").groupby(group["date"].dt.floor("D"))["value"].last()
    start, end = daily.index.min(), daily.index.max()
    calendar_days = max((end - start).days + 1, 1)
    gap_days = daily.index.to_series().diff().dt.days.max()
    largest_gap_days = 0 if pd.isna(gap_days) else int(gap_days)
    age_days = int((pd.Timestamp.now().normalize() - end.normalize()).days)
    row = {
        "observations": int(len(daily)),
        "latest_observation_age_days": age_days,
        "first_date": start.date().isoformat(),
        "last_date": end.date().isoformat(),
        "calendar_span_days": int(calendar_days),
        "daily_density_pct": round(100 * len(daily) / calendar_days, 2),
        "largest_gap_days": largest_gap_days,
        "frequencies": {},
    }
    s = daily.copy()
    s.index = pd.DatetimeIndex(s.index)
    for label, (freq, minimum) in FREQUENCIES.items():
        # Resampling stock data: take the last genuine observation in each bin.
        period_series = s.resample(freq).last()
        binned = period_series.dropna()
        period_freq = {"daily": "D", "weekly": "W-SUN", "monthly": "M", "yearly": "Y"}[label]
        period_numbers = binned.index.to_period(period_freq).asi8 if len(binned) else []
        missing_periods = 0
        if len(period_numbers) > 1:
            missing_periods = int(max(period_numbers[i] - period_numbers[i - 1] - 1 for i in range(1, len(period_numbers))))
        max_allowed_gap = {"daily": 14, "weekly": 3, "monthly": 2, "yearly": 1}[label]
        interpolation_limit = {"daily": 3, "weekly": 1, "monthly": 1, "yearly": 0}[label]
        filled = period_series.interpolate(limit=interpolation_limit, limit_area="inside") if interpolation_limit > 0 else period_series.copy()
        missing_positions = filled.isna().to_numpy().nonzero()[0]
        segment_start = int(missing_positions[-1] + 1) if len(missing_positions) else 0
        usable_segment = filled.iloc[segment_start:].dropna()
        app_minimum = {"daily": 60, "weekly": 26, "monthly": 18, "yearly": 8}[label]
        row["frequencies"][label] = {
            "nonempty_periods": int(len(binned)),
            "eligible_for_baseline_models": bool(len(binned) >= minimum),
            "coverage_quality_pass": bool(len(binned) >= minimum and missing_periods <= max_allowed_gap),
            "latest_contiguous_usable_periods": int(len(usable_segment)),
            "app_statistical_eligible": bool(len(usable_segment) >= app_minimum),
            "app_minimum_periods": app_minimum,
            "max_missing_periods_between_observations": missing_periods,
            "max_allowed_missing_periods": max_allowed_gap,
            "minimum_periods_for_baseline": minimum,
            "first_period": binned.index.min().date().isoformat() if len(binned) else None,
            "last_period": binned.index.max().date().isoformat() if len(binned) else None,
        }
    return row


def main() -> None:
    frames = [load_source(path) for path in SOURCES]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise RuntimeError("No supported reservoir observation files were found.")
    data = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["date", "reservoir", "state", "metric", "unit", "value", "source_file"]
    )
    series = []
    for (state, reservoir, metric, unit), group in data.groupby(
        ["state", "reservoir", "metric", "unit"], dropna=False
    ):
        item = {"state": str(state), "reservoir": str(reservoir), "metric": str(metric), "unit": str(unit)}
        item.update(summarise(group))
        item["source_files"] = sorted(group["source_file"].unique().tolist())
        series.append(item)

    totals = {}
    for label in FREQUENCIES:
        eligible = sum(item["frequencies"][label]["eligible_for_baseline_models"] for item in series)
        quality = sum(item["frequencies"][label]["coverage_quality_pass"] for item in series)
        app_eligible = sum(item["frequencies"][label]["app_statistical_eligible"] for item in series)
        totals[label] = {
            "series_total": len(series),
            "series_meeting_baseline_minimum": int(eligible),
            "series_passing_gap_quality": int(quality),
            "series_eligible_in_app": int(app_eligible),
            "minimum_periods": FREQUENCIES[label][1],
        }
    result = {
        "status": "success",
        "note": (
            "Weekly/monthly/yearly values are period-end observations selected from actual records. "
            "Aggregation reduces sampling frequency; it does not create new independent observations. "
            "Water level and storage are audited separately and are never combined."
        ),
        "source_files_found": [p.name for p in SOURCES if p.exists()],
        "raw_rows_loaded": int(len(data)),
        "series_count": len(series),
        "frequency_totals": totals,
        "series": sorted(series, key=lambda x: (x["metric"], x["state"], x["reservoir"])),
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "series"}, indent=2))
    print(f"Detailed series audit written to {OUT}")


if __name__ == "__main__":
    main()
