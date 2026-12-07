"""Discover and ingest reservoir observations from NWDP.

Storage, water level and discharge remain separate variables with explicit units.
The output preserves source provenance and canonicalises state names before
deduplication. Discharge is ingested for future hydrological analysis but is
not treated as reservoir storage or used as a forecast target in the app.
"""
from __future__ import annotations

import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
OUT = DATA / "india_reservoir_observations.csv.gz"
STATUS = DATA / "nwdp_refresh_status.json"
AUDIT = DATA / "reservoir_coverage_audit.csv"
BASE = "https://nwdp.nwic.gov.in"
HEAD = {"User-Agent": "JalDrishti/1.0 (academic public-data research)"}
SESSION = requests.Session()
SESSION.headers.update(HEAD)
KEY = re.compile(r"reservoir|dam storage|reservoir storage|reservoir level|reservoir discharge", re.I)

# Local Government Directory state/UT codes used by NWDP.
STATE_CODE_MAP = {
    "2": "Himachal Pradesh", "3": "Punjab", "5": "Uttarakhand",
    "6": "Haryana", "8": "Rajasthan", "9": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh",
    "13": "Nagaland", "14": "Manipur", "15": "Mizoram",
    "16": "Tripura", "17": "Meghalaya", "18": "Assam",
    "19": "West Bengal", "20": "Jharkhand", "21": "Odisha",
    "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "27": "Maharashtra", "28": "Andhra Pradesh", "29": "Karnataka",
    "30": "Goa", "32": "Kerala", "33": "Tamil Nadu", "36": "Telangana",
}
STATE_NAMES = sorted(set(STATE_CODE_MAP.values()), key=len, reverse=True)


def normalise_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def get(url: str, timeout: int = 45):
    response = SESSION.get(url, timeout=timeout)
    response.raise_for_status()
    return response


def state_from_title(title: str) -> str:
    for state in STATE_NAMES:
        if re.search(r"\b" + re.escape(state) + r"\b", title, re.I):
            return state
    # Some CWC NWDP resource filenames use short state tokens rather than names.
    token_map = {
        "od": "Odisha", "mp": "Madhya Pradesh", "ap": "Andhra Pradesh",
        "ka": "Karnataka", "wb": "West Bengal", "uk": "Uttarakhand",
    }
    text = str(title).lower()
    for token, state in token_map.items():
        if re.search(r"[_\-/]" + token + r"[_\-/]", text):
            return state
    return ""


def canonical_state(value: object, state_hint: str = "") -> str:
    raw = str(value or "").strip()
    if re.fullmatch(r"\d+\.0+", raw):
        raw = raw.split(".", 1)[0]
    if raw.lower() in {"", "nan", "none", "null", "reservoir", "not specified", "unknown"}:
        return state_hint or "Not specified"
    if raw.isdigit():
        return STATE_CODE_MAP.get(raw, state_hint or "Not specified")
    for state in STATE_NAMES:
        if raw.casefold() == state.casefold():
            return state
    return state_hint or raw.title()


def canonicalise_state_column(frame: pd.DataFrame) -> pd.Series:
    """Vectorised state canonicalisation for large historical snapshots."""
    raw = frame.get("state", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)
    mapped = raw.map(STATE_CODE_MAP)
    canonical = mapped.fillna(raw)
    source = frame.get("source_dataset", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str)
    resource = frame.get("source_resource", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str)
    source_keys = (source + " " + resource).drop_duplicates()
    hint_map = {key: state_from_title(key) for key in source_keys}
    hints = (source + " " + resource).map(hint_map).fillna("")
    invalid = canonical.str.lower().isin({"", "nan", "none", "null", "reservoir", "not specified", "unknown"}) | canonical.str.fullmatch(r"\d+")
    canonical = canonical.where(~invalid, hints.where(hints.ne(""), "Not specified"))
    return canonical


def discover_dataset_pages() -> dict[str, str]:
    found: dict[str, str] = {}
    for page in range(1, 31):
        url = f"{BASE}/dataset/?page={page}"
        try:
            soup = BeautifulSoup(get(url).text, "html.parser")
        except Exception as exc:
            print("Catalogue page error", page, str(exc)[:160])
            continue
        for anchor in soup.find_all("a", href=True):
            href = urljoin(BASE, anchor["href"])
            label = " ".join(anchor.get_text(" ", strip=True).split())
            if "/dataset/" in urlparse(href).path and KEY.search(label) and href.rstrip("/") != url.rstrip("/"):
                found[href.split("?")[0]] = label
    for term in ("reservoir", "reservoir storage", "reservoir level", "reservoir discharge"):
        try:
            soup = BeautifulSoup(get(f"{BASE}/dataset/?q={requests.utils.quote(term)}").text, "html.parser")
            for anchor in soup.find_all("a", href=True):
                href = urljoin(BASE, anchor["href"])
                label = " ".join(anchor.get_text(" ", strip=True).split())
                if "/dataset/" in urlparse(href).path and KEY.search(label):
                    found[href.split("?")[0]] = label
        except Exception:
            pass
    return found


def dataset_resources(url: str):
    soup = BeautifulSoup(get(url).text, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url.rstrip("/").split("/")[-1]
    description = " ".join((soup.get_text(" ", strip=True) or "").split())[:1600]
    resources = []
    for anchor in soup.find_all("a", href=True):
        href = urljoin(url, anchor["href"])
        label = " ".join(anchor.get_text(" ", strip=True).split())
        low = (href + " " + label).lower()
        if any(ext in low for ext in (".csv", ".xlsx", ".xls", ".json")) or "download" in low:
            if urlparse(href).netloc.endswith("nwic.gov.in"):
                resources.append((href, label))
    return title, description, list(dict.fromkeys(resources))


def read_resource(url: str) -> pd.DataFrame:
    response = get(url, timeout=90)
    content_type = response.headers.get("Content-Type", "").lower()
    if "json" in content_type or url.lower().endswith(".json"):
        obj = response.json()
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            for key in ("data", "records", "result", "results"):
                if isinstance(obj.get(key), list):
                    return pd.DataFrame(obj[key])
        raise ValueError("JSON resource did not contain a tabular record list")
    if url.lower().endswith((".xlsx", ".xls")) or "spreadsheet" in content_type:
        return pd.read_excel(io.BytesIO(response.content))
    try:
        return pd.read_csv(io.BytesIO(response.content), low_memory=False)
    except Exception:
        return pd.read_csv(io.BytesIO(response.content), encoding="latin-1", low_memory=False)


def find_column(columns, exact: list[str], contains: list[str]):
    lookup = {normalise_header(col): col for col in columns}
    for candidate in exact:
        if candidate in lookup:
            return lookup[candidate]
    for candidate in contains:
        for key, original in lookup.items():
            if candidate in key:
                return original
    return None


def metric_and_unit(value_column: object, dataset_title: str, resource_url: str):
    header = normalise_header(value_column)
    context = (dataset_title + " " + resource_url).lower()
    if "discharge" in header or "discharge" in context:
        unit = "m3/s" if any(x in header for x in ("cumec", "m3 s", "m3 sec", "cms")) else ""
        return "discharge", unit
    if "level" in header or "water level" in context:
        return "level", "metres"
    if any(x in header for x in ("storage", "capacity")) or "storage" in context:
        if "bcm" in header:
            return "storage", "BCM"
        return "storage", "MCM"
    return "", ""


def standardise(df: pd.DataFrame, dataset: str, resource: str, state_hint: str = "") -> pd.DataFrame:
    # A BOM can survive in the first CSV column name.
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    date_col = find_column(df.columns,
        ["data acquisition time", "observation date", "date time", "datetime", "timestamp", "date"],
        ["data acquisition time", "observation date", "datetime", "timestamp", "date"])
    station_col = find_column(df.columns,
        ["reservoir name", "station name", "station", "reservoir", "dam name", "site name"],
        ["reservoir name", "station name", "station", "reservoir", "dam name", "site name"])
    value_col = find_column(df.columns,
        ["manual daily reservoir storage mcm", "manual daily reservoir water level m",
         "reservoir storage mcm", "live storage mcm", "reservoir discharge cumecs",
         "discharge cumecs", "water level m", "reservoir level m"],
        ["reservoir discharge", "discharge", "reservoir storage", "live storage",
         "storage mcm", "storage bcm", "water level", "reservoir level", "level m"])
    if not date_col or not station_col or not value_col:
        raise ValueError(f"Unrecognised observation schema: {list(df.columns)[:35]}")
    metric, unit = metric_and_unit(value_col, dataset, resource)
    if not metric:
        raise ValueError(f"Could not identify metric/unit from value column: {value_col}")

    state_col = find_column(df.columns, ["state", "state name"], ["state name", "state"])
    state_code_col = find_column(df.columns, ["state lgd code", "state code"], ["state lgd code", "state code"])
    raw_state = df[state_col] if state_col else pd.Series([""] * len(df), index=df.index)
    raw_code = df[state_code_col] if state_code_col else pd.Series([""] * len(df), index=df.index)
    states = []
    codes = []
    for value, code in zip(raw_state, raw_code):
        state = canonical_state(value, state_hint)
        code_text = str(code).strip()
        if state == "Not specified" and code_text.isdigit():
            state = canonical_state(code_text, state_hint)
        if not code_text.isdigit() and str(value).strip().isdigit():
            code_text = str(value).strip()
        if not code_text.isdigit():
            reverse = {v: k for k, v in STATE_CODE_MAP.items()}
            code_text = reverse.get(state, "")
        states.append(state)
        codes.append(code_text if code_text.isdigit() else "")

    timestamp = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    values = pd.to_numeric(df[value_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    if metric == "storage" and unit == "BCM":
        values = values * 1000.0
        unit = "MCM"
    elif metric == "discharge" and not unit:
        # Unit must be explicit; never assume cumecs for an ambiguous discharge column.
        raise ValueError(f"Discharge unit is not explicit in header: {value_col}")

    out = pd.DataFrame({
        "timestamp": timestamp,
        "date": timestamp.dt.floor("D"),
        "reservoir": df[station_col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True),
        "state": states,
        "state_lgd_code": codes,
        "value": values,
        "metric": metric,
        "unit": unit,
        "source_dataset": dataset,
        "source_resource": resource,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
    }).dropna(subset=["timestamp", "value"])
    out = out[out["reservoir"].ne("") & out["reservoir"].str.lower().ne("nan")]
    out = out[out["value"].map(lambda x: pd.notna(x) and abs(float(x)) < 1e12)]
    # For multiple intraday readings from one resource, keep the last timestamp.
    out = (out.sort_values("timestamp")
        .groupby(["date", "reservoir", "state", "metric", "unit", "source_dataset", "source_resource"], as_index=False)
        .tail(1).drop(columns=["timestamp"]))
    return out


def load_existing_snapshot() -> pd.DataFrame:
    if not OUT.exists():
        return pd.DataFrame()
    old = pd.read_csv(OUT, compression="gzip", low_memory=False)
    for col, default in [
        ("state_lgd_code", ""), ("source_dataset", "Existing NWDP snapshot"),
        ("source_resource", ""), ("retrieved_at_utc", ""),
        ("unit", "not specified"), ("metric", "unknown"),
    ]:
        if col not in old:
            old[col] = default
    old["state"] = canonicalise_state_column(old)
    old["state_lgd_code"] = old["state_lgd_code"].fillna("").astype(str)
    old["date"] = pd.to_datetime(old["date"], errors="coerce", dayfirst=True).dt.floor("D")
    old["value"] = pd.to_numeric(old["value"], errors="coerce")
    old["metric"] = old["metric"].astype(str).str.lower().str.strip()
    old["unit"] = old["unit"].astype(str).str.strip()
    old["reservoir"] = old["reservoir"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return old


def build_quality_audit(frame: pd.DataFrame, as_of: object | None = None) -> tuple[pd.DataFrame, dict]:
    rows = []
    today = (pd.Timestamp(as_of).normalize() if as_of is not None
             else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize())
    valid = frame.dropna(subset=["date", "value"]).copy()
    valid["date"] = pd.to_datetime(valid["date"], errors="coerce").dt.floor("D")
    valid = valid.dropna(subset=["date"])
    future_mask = valid["date"] > today
    future_dated_excluded = int(future_mask.sum())
    valid = valid.loc[~future_mask].copy()
    for (state, reservoir, metric, unit), group in valid.groupby(["state", "reservoir", "metric", "unit"]):
        daily = group.groupby("date")["value"].last().sort_index()
        first, last = daily.index.min(), daily.index.max()
        age = max(0, int((today - last.normalize()).days))
        span_days = max(1, int((last - first).days) + 1)
        density = min(1.0, len(daily) / span_days)
        gaps = daily.index.to_series().diff().dt.days.dropna()
        max_gap = int(gaps.max()) if not gaps.empty else 0
        daily_count = int(len(daily))
        monthly = daily.resample("ME").last().dropna()
        weekly = daily.resample("W-SUN").last().dropna()
        rows.append({
            "state": state, "reservoir": reservoir, "metric": metric, "unit": unit,
            "first_observation": first.date().isoformat(),
            "last_observation": last.date().isoformat(),
            "observation_count": daily_count,
            "observation_density": round(float(density), 3),
            "max_gap_days": max_gap,
            "latest_observation_age_days": age,
            "fresh_within_14_days": bool(age <= 14),
            "monthly_periods": int(len(monthly)),
            "weekly_periods": int(len(weekly)),
            "statistical_monthly_eligible": bool(len(monthly) >= 18),
            "ml_monthly_eligible": bool(len(monthly) >= 36),
            "dl_monthly_eligible": bool(len(monthly) >= 60),
            "statistical_weekly_eligible": bool(len(weekly) >= 26),
            "ml_weekly_eligible": bool(len(weekly) >= 52),
            "dl_weekly_eligible": bool(len(weekly) >= 104),
        })
    audit = pd.DataFrame(rows).sort_values(["state", "metric", "reservoir"]) if rows else pd.DataFrame()
    storage = audit[audit["metric"].eq("storage")] if not audit.empty else audit
    summary = {
        "series_total": int(len(audit)),
        "future_dated_observations_excluded": future_dated_excluded,
        "storage_series_total": int(len(storage)),
        "storage_series_with_180_observations": int((storage["observation_count"] >= 180).sum()) if not storage.empty else 0,
        "storage_series_fresh_within_14_days": int(storage["fresh_within_14_days"].sum()) if not storage.empty else 0,
        "storage_monthly_statistical_eligible": int(storage["statistical_monthly_eligible"].sum()) if not storage.empty else 0,
        "storage_monthly_ml_eligible": int(storage["ml_monthly_eligible"].sum()) if not storage.empty else 0,
        "storage_monthly_dl_eligible": int(storage["dl_monthly_eligible"].sum()) if not storage.empty else 0,
        "metrics": {str(k): int(v) for k, v in valid["metric"].value_counts().to_dict().items()},
        "states_with_storage": sorted(storage["state"].dropna().unique().tolist()) if not storage.empty else [],
    }
    return audit, summary


def main():
    datasets = discover_dataset_pages()
    records, report = [], []
    successful = 0
    for url, label in datasets.items():
        try:
            title, description, resources = dataset_resources(url)
            if not KEY.search(title + " " + description):
                continue
            state_hint = state_from_title(title + " " + label)
            candidates = [item for item in resources if any(ext in item[0].lower() for ext in (".csv", ".xlsx", ".xls", ".json")) or "download" in item[1].lower()]
            loaded, errors = 0, []
            for resource, resource_label in candidates[:10]:
                try:
                    resource_state_hint = state_from_title(title + " " + label + " " + resource_label + " " + resource) or state_hint
                    raw = read_resource(resource)
                    clean = standardise(raw, title, resource, resource_state_hint)
                    if not clean.empty:
                        records.append(clean)
                        loaded += len(clean)
                except Exception as exc:
                    errors.append(str(exc)[:220])
            if loaded:
                successful += 1
            report.append({
                "dataset": title, "url": url, "resources_found": len(resources),
                "records_loaded": loaded, "state_hint": state_hint,
                "errors": "; ".join(errors[:4]),
            })
            time.sleep(0.15)
        except Exception as exc:
            report.append({"dataset": label, "url": url, "records_loaded": 0, "errors": str(exc)[:250]})

    if not records:
        status = {
            "status": "failed", "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "catalogue_datasets_discovered": len(datasets), "datasets_loaded": 0,
            "records_loaded": 0,
            "message": "No reservoir dataset produced a recognised observation table. Existing snapshot was not overwritten.",
            "details": report,
        }
        STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise RuntimeError(status["message"])

    fresh = pd.concat(records, ignore_index=True)
    old = load_existing_snapshot()
    combined = pd.concat([old, fresh], ignore_index=True) if not old.empty else fresh.copy()
    combined["state"] = canonicalise_state_column(combined)
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce", dayfirst=True).dt.floor("D")
    combined["value"] = pd.to_numeric(combined["value"], errors="coerce")
    combined = combined.dropna(subset=["date", "value"])
    combined["reservoir_key"] = combined["reservoir"].astype(str).str.casefold().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    combined = combined.sort_values("retrieved_at_utc").drop_duplicates(
        ["date", "reservoir_key", "state", "metric", "unit"], keep="last"
    ).drop(columns=["reservoir_key"])
    combined.to_csv(OUT, index=False, compression="gzip")

    audit, summary = build_quality_audit(combined)
    if not audit.empty:
        audit.to_csv(AUDIT, index=False)
    status = {
        "status": "success",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "catalogue_datasets_discovered": len(datasets),
        "datasets_loaded_this_run": successful,
        "records_this_run": int(len(fresh)),
        "records_retained": int(len(combined)),
        "latest_observation": str(pd.to_datetime(fresh["date"]).max().date()),
        "source": "NWDP public dataset catalogue; CWC and state-agency resources with source provenance",
        "quality_summary": summary,
        "details": report,
    }
    STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
