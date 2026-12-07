"""Create a per-reservoir quality/freshness audit from the checked-in NWDP snapshot."""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.fetch_nwdp_reservoirs import OUT, AUDIT, build_quality_audit, canonical_state, state_from_title

def main():
    if not OUT.exists():
        raise FileNotFoundError(f"Missing national snapshot: {OUT}")
    frame = pd.read_csv(OUT, compression="gzip", low_memory=False)
    required = {"date", "reservoir", "state", "value", "metric", "unit"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Snapshot missing columns: {sorted(missing)}")
    if "source_dataset" not in frame:
        frame["source_dataset"] = "NWDP national snapshot"
    frame["state"] = frame.apply(
        lambda row: canonical_state(row.get("state", ""), state_from_title(str(row.get("source_dataset", "")))),
        axis=1,
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", dayfirst=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    audit, summary = build_quality_audit(frame)
    if audit.empty:
        raise ValueError("No usable reservoir series found in snapshot")
    audit.to_csv(AUDIT, index=False)
    print(f"Coverage audit written: {AUDIT}; series={len(audit)}; summary={summary}")

if __name__ == "__main__":
    main()
