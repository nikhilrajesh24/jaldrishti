"""Probe the public CWC RSMS portal for a reproducible, public weekly data feed.

This is a diagnostic only: it does not write observations into the production snapshot.
"""
from __future__ import annotations
import json, re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://rsms.cwc.gov.in/frameWork/web/public-dashboard"
OUT = Path("cwc_rsms_probe.json")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; JalDrishtiAcademicResearch/1.0)",
    "Accept": "text/html,application/xhtml+xml,application/json,*/*",
}

def main():
    report = {
        "portal": BASE,
        "access": "unknown",
        "http_status": None,
        "final_url": None,
        "content_type": None,
        "page_title": None,
        "links": [],
        "scripts": [],
        "candidate_api_urls": [],
        "notes": [],
    }
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        response = session.get(BASE, timeout=45)
        report["http_status"] = response.status_code
        report["final_url"] = response.url
        report["content_type"] = response.headers.get("Content-Type", "")
        report["access"] = "html" if response.ok and "html" in report["content_type"].lower() else "blocked_or_non_html"
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        report["page_title"] = soup.title.get_text(" ", strip=True) if soup.title else None
        for a in soup.find_all("a", href=True):
            href = urljoin(response.url, a["href"])
            label = " ".join(a.get_text(" ", strip=True).split())
            if any(x in (href + " " + label).lower() for x in ("bulletin", ".pdf", "download", "reservoir", "report")):
                report["links"].append({"label": label[:180], "url": href})
        for tag in soup.find_all("script", src=True):
            report["scripts"].append(urljoin(response.url, tag["src"]))
        # Inline configuration can expose API routes without requiring authentication.
        text = response.text
        patterns = [
            r"""https?://[^"' ]+""",
            r"""["']([^"']*(?:api|bulletin|reservoir|report|download)[^"']*)["']""",
        ]
        candidates = set()
        for pattern in patterns:
            for match in re.findall(pattern, text, flags=re.I):
                value = match if isinstance(match, str) else match[0]
                if re.search(r"api|bulletin|reservoir|report|download", value, re.I):
                    candidates.add(urljoin(response.url, value))
        report["candidate_api_urls"] = sorted(candidates)[:100]
        # Inspect publicly linked JS bundles for endpoint strings; no authenticated calls.
        for js_url in report["scripts"][:20]:
            try:
                js = session.get(js_url, timeout=25)
                if not js.ok or len(js.content) > 5_000_000:
                    continue
                for match in re.findall(r"""["']([^"' ]*(?:api|bulletin|reservoir|report|download)[^"' ]*)["']""", js.text, flags=re.I):
                    if len(match) < 500:
                        report["candidate_api_urls"].append(urljoin(js_url, match))
            except Exception as exc:
                report["notes"].append(f"JS fetch failed for {js_url}: {str(exc)[:120]}")
        report["candidate_api_urls"] = sorted(set(report["candidate_api_urls"]))[:200]
        if not report["links"] and not report["candidate_api_urls"]:
            report["notes"].append("No obvious public bulletin/download/API links were exposed in the initial HTML or linked JS.")
    except Exception as exc:
        report["access"] = "request_failed"
        report["notes"].append(f"{type(exc).__name__}: {str(exc)[:500]}")
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["access"] == "request_failed":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
