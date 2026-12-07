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

def parse_pdf(url, label, report_date):
    import pdfplumber
    raw=get(url,timeout=60).content
    rows=[]
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        for page_no,page in enumerate(pdf.pages):
            for table in (page.extract_tables() or []):
                for row in table:
                    if not row: continue
                    cells=[" ".join(str(x or "").replace("\n"," ").split()) for x in row]
                    joined=" | ".join(cells)
                    if not re.search(r"[A-Za-z]{3}", joined): continue
                    # Retain raw row and normalize only when a reservoir name and storage value are identifiable.
                    nums=[]
                    for c in cells:
                        m=re.fullmatch(r"[-+]?\d[\d,]*(?:\.\d+)?%?",c.strip())
                        if m: nums.append(c.strip())
                    if len(cells) < 2: continue
                    name=cells[0].strip(" .:-")
                    if not name or name.lower() in {"reservoir","state","total","region","all india","sl. no.","s.no."}: continue
                    if not re.search(r"[A-Za-z]{3}",name): continue
                    # Typical CWC bulletin reservoir table: capacity, current storage, %,
                    # last-year storage/% and normal storage/%. Only store fields when
                    # table structure exposes a numeric live-storage cell.
                    numeric=[]
                    for c in cells[1:]:
                        cleaned=c.replace(",","").replace("%","").strip()
                        try: numeric.append(float(cleaned))
                        except ValueError: numeric.append(None)
                    if not numeric or all(v is None for v in numeric): continue
                    # Keep source row fields; infer live storage only for common table schemas.
                    # Do not guess units/columns from unlabelled layouts.
                    rows.append({"report_date":report_date,"reservoir_raw":name,
                                 "raw_cells":json.dumps(cells,ensure_ascii=False),
                                 "page":page_no+1,"source_url":url,"source_label":label})
    return rows

def main():
    candidates=discover()
    if not candidates:
        raise RuntimeError("No official CWC bulletin PDF links could be discovered from the public index pages.")
    all_rows=[]
    attempted=[]
    for date,url,label in candidates[:20]:
        if not date: continue
        try:
            rows=parse_pdf(url,label,date)
            attempted.append({"date":date,"url":url,"rows":len(rows)})
            if rows: all_rows.extend(rows)
            # Latest valid bulletin is enough for current national snapshot; keep previous rows already stored.
            if rows: break
        except Exception as e:
            attempted.append({"date":date,"url":url,"error":str(e)[:300]})
    if not all_rows:
        raise RuntimeError("Official PDF was reached, but no safely interpretable reservoir table rows were extracted. Existing snapshot was not overwritten.")
    new=pd.DataFrame(all_rows)
    if OUT.exists():
        old=pd.read_csv(OUT)
        combined=pd.concat([old,new],ignore_index=True).drop_duplicates(["report_date","reservoir_raw","raw_cells"],keep="last")
    else: combined=new
    combined.to_csv(OUT,index=False)
    status={"status":"success","source":"CWC RSMS official weekly bulletin","retrieved_at_utc":datetime.now(timezone.utc).isoformat(),
            "latest_bulletin_date":str(new.report_date.max()),"parsed_rows":int(len(new)),
            "history_rows":int(len(combined)),"attempts":attempted,
            "note":"Rows retain raw bulletin cells. No storage metric is inferred until the table headers/schema are validated."}
    STATUS.write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2))

if __name__=="__main__": main()
