"""Fetch the latest publicly published CWC national reservoir storage bulletin.

This pipeline deliberately reports only rows actually parsed from official CWC bulletins.
CWC publishes a weekly bulletin; this is not a real-time telemetry API.
"""
from __future__ import annotations
import io, re, json, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
OUT = DATA / "national_reservoir_weekly.csv"
STATUS = DATA / "refresh_status.json"
HEADERS = {"User-Agent": "JalDrishti academic research contact: public CWC bulletin downloader"}
INDEXES = [
    "https://rsms.cwc.gov.in/frameWork/web/public-dashboard",
    "https://cwc.gov.in/reservoirs-storage-bulletin",
]
DATE_RE = re.compile(r"(\d{1,2})[-_/](\d{1,2})[-_/](20\d{2})")

def get(url, timeout=35):
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r

def bulletin_date(text, url):
    s = (text + " " + url).replace("%20", " ")
    m = DATE_RE.search(s)
    if m:
        a,b,y = map(int,m.groups())
        for day,month in ((a,b),(b,a)):
            try: return datetime(y,month,day).date().isoformat()
            except ValueError: pass
    m = re.search(r"(20\d{2})[-_](\d{2})[-_](\d{2})", s)
    if m:
        y,mo,d=map(int,m.groups())
        try: return datetime(y,mo,d).date().isoformat()
        except ValueError: pass
    return None

def discover():
    links=[]
    for page in INDEXES:
        try:
            soup=BeautifulSoup(get(page).text,"html.parser")
            for a in soup.find_all("a",href=True):
                href=urljoin(page,a["href"])
                label=" ".join(a.get_text(" ",strip=True).split())
                if ".pdf" in urlparse(href).path.lower() and ("bulletin" in (label+" "+href).lower() or "reservoir" in (label+" "+href).lower()):
                    links.append((bulletin_date(label,href),href,label))
        except Exception as e:
            print(f"Index unavailable {page}: {e}")
    # A latest bulletin can be linked from an official page with a generic label.
    return sorted(set(links), key=lambda x: x[0] or "", reverse=True)

STATE_ALIASES = {
    "chattisgarh": "Chhattisgarh", "chhattisgarh": "Chhattisgarh",
    "gujrat": "Gujarat", "gujarat": "Gujarat",
    "uttaranchal": "Uttarakhand",
}
STATE_NAMES = [
    "Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh","Goa",
    "Gujarat","Haryana","Himachal Pradesh","Jharkhand","Karnataka","Kerala",
    "Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram","Nagaland",
    "Odisha","Punjab","Rajasthan","Sikkim","Tamil Nadu","Telangana","Tripura",
    "Uttar Pradesh","Uttarakhand","West Bengal",
]

def safe_float(value):
    try:
        cleaned = str(value or "").replace(",", "").replace("%", "").strip()
        return float(cleaned) if cleaned not in {"", "-", "—", "None"} else None
    except (TypeError, ValueError):
        return None


def identify_state(value):
    cleaned = " ".join(str(value or "").split()).strip(" .:-")
    if not cleaned:
        return None
    key = cleaned.lower()
    if key in STATE_ALIASES:
        return STATE_ALIASES[key]
    for state in STATE_NAMES:
        if key == state.lower():
            return state
    return None


def parse_pdf(url, label, report_date):
    """Extract reservoir-level weekly storage and level from CWC's official tables.

    The CWC regional/state weekly table uses fixed documented columns:
    reservoir name (1), current level metres (3), live capacity BCM (4),
    current live storage BCM (5), and date (6), with zero-based indexing.
    """
    import pdfplumber
    raw = get(url, timeout=90).content
    rows = []
    current_state = None
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        for page_no, page in enumerate(pdf.pages):
            page_text = (page.extract_text() or "").upper()
            if "REGION/STATE WISE WEEKLY REPORT" not in page_text:
                continue
            for table in (page.extract_tables() or []):
                for row in table:
                    if not row:
                        continue
                    cells = [" ".join(str(x or "").replace("\n", " ").split()) for x in row]
                    if not cells:
                        continue
                    first = cells[0].strip()
                    state_header = identify_state(first)
                    if state_header and all(not cell for cell in cells[1:]):
                        current_state = state_header
                        continue
                    # A reservoir data row begins with a serial number and a name.
                    if len(cells) < 7 or not re.fullmatch(r"\d{1,3}", first):
                        continue
                    name = cells[1].strip(" .:-")
                    if not name or not re.search(r"[A-Za-z]{3}", name):
                        continue
                    level_m = safe_float(cells[3])
                    capacity_bcm = safe_float(cells[4])
                    storage_bcm = safe_float(cells[5])
                    if capacity_bcm is None or storage_bcm is None or capacity_bcm <= 0 or storage_bcm < 0:
                        continue
                    # Avoid treating non-reservoir rows as data; actual storage cannot
                    # materially exceed the stated live capacity at FRL.
                    if storage_bcm > capacity_bcm * 1.25:
                        continue
                    current_pct = safe_float(cells[7]) if len(cells) > 7 else None
                    last_year_pct = safe_float(cells[8]) if len(cells) > 8 else None
                    normal_pct = safe_float(cells[9]) if len(cells) > 9 else None
                    rows.append({
                        "report_date": report_date,
                        "reservoir_raw": name,
                        "reservoir": name,
                        "state": current_state or "Not specified",
                        "water_level_m": level_m,
                        "live_capacity_bcm": capacity_bcm,
                        "storage_bcm": storage_bcm,
                        "storage_mcm": storage_bcm * 1000.0,
                        "storage_pct": current_pct,
                        "last_year_storage_pct": last_year_pct,
                        "normal_storage_pct": normal_pct,
                        "raw_cells": json.dumps(cells, ensure_ascii=False),
                        "page": page_no + 1,
                        "source_url": url,
                        "source_label": label,
                    })
    return rows

def main():
    candidates = discover()
    if not candidates:
        raise RuntimeError("No official CWC bulletin PDF links could be discovered from the public index pages.")
    all_rows = []
    attempted = []
    # Backfill up to one year of weekly bulletins where the public archive exposes them.
    for date, url, label in candidates[:52]:
        if not date:
            continue
        try:
            rows = parse_pdf(url, label, date)
            attempted.append({"date": date, "url": url, "rows": len(rows)})
            if rows:
                all_rows.extend(rows)
        except Exception as exc:
            attempted.append({"date": date, "url": url, "error": str(exc)[:300]})
        time.sleep(0.1)
    if not all_rows:
        raise RuntimeError("Official CWC PDFs were reached, but no reservoir-level storage rows could be safely extracted. Existing snapshot was not overwritten.")
    new = pd.DataFrame(all_rows)
    if OUT.exists():
        old = pd.read_csv(OUT, low_memory=False)
        combined = pd.concat([old, new], ignore_index=True).drop_duplicates(
            ["report_date", "reservoir_raw", "raw_cells"], keep="last"
        )
    else:
        combined = new
    combined.to_csv(OUT, index=False)
    status = {
        "status": "success",
        "source": "CWC RSMS official weekly reservoir storage bulletin",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_bulletin_date": str(new.report_date.max()),
        "parsed_rows_this_run": int(len(new)),
        "history_rows": int(len(combined)),
        "unique_reservoirs": int(combined["reservoir_raw"].nunique()),
        "bulletins_parsed": int(new["report_date"].nunique()),
        "attempts": attempted,
        "note": "Storage is parsed from the official current live storage (BCM) column and converted to MCM. Water level remains a separate metres series. Bulletin cadence is weekly, not daily.",
    }
    STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
