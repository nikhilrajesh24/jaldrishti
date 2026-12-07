"""Discover and ingest India-wide reservoir datasets from NWDP's public catalogue.

The portal is federated: datasets can be published by CWC and state agencies.
This discovers all catalogue entries whose title/description identify reservoir
observations, downloads CSV resources, and preserves dataset/resource provenance.
It does not pretend the result is a uniform national telemetry feed.
"""
from __future__ import annotations
import io, json, re, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"; DATA.mkdir(exist_ok=True)
OUT=DATA/"india_reservoir_observations.csv.gz"
STATUS=DATA/"nwdp_refresh_status.json"
BASE="https://nwdp.nwic.gov.in"
HEAD={"User-Agent":"JalDrishti/1.0 (academic public-data research)"}
S=requests.Session(); S.headers.update(HEAD)
KEY=re.compile(r"reservoir|dam storage|reservoir storage|reservoir level",re.I)

def get(url,timeout=45):
    r=S.get(url,timeout=timeout); r.raise_for_status(); return r

def discover_dataset_pages():
    found={}
    for page in range(1,31):
        url=f"{BASE}/dataset/?page={page}"
        try: soup=BeautifulSoup(get(url).text,"html.parser")
        except Exception as e:
            print("Catalogue page error",page,str(e)[:160]); continue
        for a in soup.find_all("a",href=True):
            href=urljoin(BASE,a["href"])
            label=" ".join(a.get_text(" ",strip=True).split())
            if "/dataset/" in urlparse(href).path and KEY.search(label) and href.rstrip("/")!=url.rstrip("/"):
                found[href.split("?")[0]]=label
    # Search result pages may expose direct links to relevant state datasets.
    for term in ("reservoir","reservoir storage","reservoir level"):
        try:
            soup=BeautifulSoup(get(f"{BASE}/dataset/?q={requests.utils.quote(term)}").text,"html.parser")
            for a in soup.find_all("a",href=True):
                href=urljoin(BASE,a["href"]); label=" ".join(a.get_text(" ",strip=True).split())
                if "/dataset/" in urlparse(href).path and KEY.search(label):
                    found[href.split("?")[0]]=label
        except Exception: pass
    return found

def dataset_resources(url):
    soup=BeautifulSoup(get(url).text,"html.parser")
    title=soup.title.get_text(" ",strip=True) if soup.title else url.rstrip("/").split("/")[-1]
    desc=" ".join((soup.get_text(" ",strip=True) or "").split())[:1200]
    resources=[]
    for a in soup.find_all("a",href=True):
        href=urljoin(url,a["href"]); label=" ".join(a.get_text(" ",strip=True).split())
        low=(href+" "+label).lower()
        if any(ext in low for ext in (".csv",".xlsx",".xls",".json")) or "download" in low:
            if urlparse(href).netloc.endswith("nwic.gov.in"):
                resources.append((href,label))
    # Remove duplicates; keep downloadable resources.
    return title,desc,list(dict.fromkeys(resources))

def read_resource(url):
    r=get(url,timeout=90)
    ctype=r.headers.get("Content-Type","").lower()
    if "json" in ctype or url.lower().endswith(".json"):
        obj=r.json()
        if isinstance(obj,list): return pd.DataFrame(obj)
        if isinstance(obj,dict):
            for k in ("data","records","result","results"):
                if isinstance(obj.get(k),list): return pd.DataFrame(obj[k])
        raise ValueError("JSON resource did not contain a tabular record list")
    if url.lower().endswith((".xlsx",".xls")) or "spreadsheet" in ctype:
        return pd.read_excel(io.BytesIO(r.content))
    try: return pd.read_csv(io.BytesIO(r.content),low_memory=False)
    except Exception: return pd.read_csv(io.BytesIO(r.content),encoding="latin-1",low_memory=False)

def standardise(df,dataset,resource,state_hint=""):
    cols={re.sub(r"[^a-z0-9]+"," ",str(c).lower()).strip():c for c in df.columns}
    def col(patterns):
        # Prefer exact header matches before substring matches. In particular,
        # "State" must win over "State LGD Code".
        for p in patterns:
            if p in cols: return cols[p]
        for p in patterns:
            for k,v in cols.items():
                if p in k: return v
        return None
    d=col(["data acquisition time","observation date","date time","datetime","timestamp","date"])
    stn=col(["reservoir name","station name","station","reservoir","dam name","site name"])
    val=col(["reservoir storage","live storage","storage mcm","storage bcm","water level","reservoir level","level m"])
    if not d or not stn or not val: raise ValueError(f"Unrecognised schema: {list(df.columns)[:20]}")
    name=str(val).lower()
    metric="level" if "level" in name else "storage"
    unit="metres" if metric=="level" else "MCM"
    statecol=col(["state name","state"])
    timestamp=pd.to_datetime(df[d],errors="coerce",dayfirst=True)
    valnum=pd.to_numeric(df[val].astype(str).str.replace(",","",regex=False),errors="coerce")
    if metric=="storage" and "bcm" in name:
        valnum=valnum*1000.0
    out=pd.DataFrame({"timestamp":timestamp,"date":timestamp.dt.floor("D"),
      "reservoir":df[stn].astype(str).str.strip(),
      "state":df[statecol].astype(str).str.strip() if statecol else state_hint,
      "value":valnum,"metric":metric,"unit":unit,"source_dataset":dataset,
      "source_resource":resource,"retrieved_at_utc":datetime.now(timezone.utc).isoformat()})
    out=out.dropna(subset=["timestamp","value"])
    out=out[out.reservoir.ne("") & out.reservoir.ne("nan")]
    # For multiple readings per day, retain the last chronological reading.
    out=(out.sort_values("timestamp")
         .groupby(["date","reservoir","state","metric","unit","source_dataset","source_resource"],as_index=False)
         .tail(1).drop(columns=["timestamp"]))
    return out

def main():
    datasets=discover_dataset_pages()
    records=[]; report=[]; successful=0
    for url,label in datasets.items():
        try:
            title,desc,resources=dataset_resources(url)
            relevant=KEY.search(title+" "+desc)
            if not relevant: continue
            csvs=[x for x in resources if any(ext in x[0].lower() for ext in (".csv",".xlsx",".xls",".json")) or "download" in x[1].lower()]
            ds_count=0; errors=[]
            for resource,rlabel in csvs[:8]:
                try:
                    frame=read_resource(resource)
                    state_match=re.search(r"\b(Arunachal Pradesh|Himachal Pradesh|Andhra Pradesh|Madhya Pradesh|Uttar Pradesh|Chhattisgarh|Maharashtra|Uttarakhand|West Bengal|Tamil Nadu|Jharkhand|Karnataka|Meghalaya|Rajasthan|Telangana|Nagaland|Gujarat|Haryana|Manipur|Mizoram|Tripura|Kerala|Odisha|Punjab|Sikkim|Assam|Bihar|Goa)\b",title,re.I)
                    clean=standardise(frame,title,resource,state_match.group(1).title() if state_match else "")
                    if not clean.empty:
                        records.append(clean); ds_count+=len(clean)
                except Exception as e: errors.append(str(e)[:180])
            if ds_count: successful+=1
            report.append({"dataset":title,"url":url,"resources_found":len(resources),"records_loaded":ds_count,"errors":"; ".join(errors[:3])})
            time.sleep(.15)
        except Exception as e:
            report.append({"dataset":label,"url":url,"records_loaded":0,"errors":str(e)[:250]})
    if not records:
        status={"status":"failed","retrieved_at_utc":datetime.now(timezone.utc).isoformat(),"datasets_discovered":len(datasets),
          "datasets_loaded":0,"records_loaded":0,"message":"No reservoir dataset produced a recognised observation table. Existing snapshot was not overwritten.","details":report}
        STATUS.write_text(json.dumps(status,indent=2),encoding="utf-8")
        raise RuntimeError(status["message"])
    fresh=pd.concat(records,ignore_index=True)
    if OUT.exists():
        old=pd.read_csv(OUT,low_memory=False,compression="gzip")
        combined=pd.concat([old,fresh],ignore_index=True).drop_duplicates(["date","reservoir","state","metric","unit","source_dataset"],keep="last")
    else: combined=fresh
    combined.to_csv(OUT,index=False,compression="gzip")
    # Quantify forecast readiness per reservoir storage series, rather than
    # treating the national row count as evidence of usable daily history.
    storage_rows=combined[combined["metric"].eq("storage")].copy()
    storage_series_total=0
    storage_series_eligible=0
    storage_series_quality=[]
    if not storage_rows.empty:
        storage_rows["date"]=pd.to_datetime(storage_rows["date"],errors="coerce").dt.floor("D")
        storage_rows=storage_rows.dropna(subset=["date","value"])
        storage_rows=(storage_rows.sort_values("retrieved_at_utc")
                      .drop_duplicates(["reservoir","state","date"],keep="last"))
        for (reservoir,state),group in storage_rows.groupby(["reservoir","state"]):
            daily=(group.groupby("date")["value"].last().sort_index().asfreq("D"))
            filled=daily.interpolate(limit=3,limit_area="inside")
            gaps=filled.isna().to_numpy().nonzero()[0]
            segment_start=int(gaps[-1]+1) if len(gaps) else 0
            usable=int(filled.iloc[segment_start:].dropna().shape[0])
            storage_series_total+=1
            eligible=usable>=180
            storage_series_eligible+=int(eligible)
            storage_series_quality.append({"reservoir":str(reservoir),"state":str(state),
                "usable_daily_observations":usable,"eligible_180_days":bool(eligible)})
    status={"status":"success","retrieved_at_utc":datetime.now(timezone.utc).isoformat(),
      "catalogue_datasets_discovered":len(datasets),"datasets_loaded":successful,
      "records_this_run":len(fresh),"records_retained":len(combined),
      "reservoir_series":int(combined[["reservoir","state","metric"]].drop_duplicates().shape[0]),
      "storage_series_total":storage_series_total,
      "storage_series_eligible_180_days":storage_series_eligible,
      "storage_series_eligible_share_pct":round(100*storage_series_eligible/storage_series_total,1) if storage_series_total else 0.0,
      "storage_series_quality":storage_series_quality,
      "latest_observation":str(pd.to_datetime(fresh.date).max().date()),
      "source":"NWDP public dataset catalogue; individual dataset/resource provenance retained",
      "details":report}
    STATUS.write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(json.dumps(status,indent=2))

if __name__=="__main__": main()
