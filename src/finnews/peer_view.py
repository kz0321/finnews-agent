"""Portable financial dashboard rendered from saved annual report data."""
from importlib.resources import files
import json
from urllib.parse import urlsplit

from .peers import CHART_METRICS


def company_dashboard_data(data):
    history = []
    for annual in data.get("rows", []):
        sales = annual.get("revenue", 0)
        gross = annual.get("gross_profit")
        if gross is None and sales > 0 and "cost_of_revenue" in annual:
            gross = sales - annual["cost_of_revenue"]
        cash = annual.get("operating_cash_flow")
        row = {
            "symbol": data["symbol"], "name": data["entity"],
            "period": {"start": annual["start"], "end": annual["end"],
                       "filings": [{"url": annual["url"], "filed": annual["filed"], "scope": "annual"}]},
            "revenue_growth": annual.get("yoy", {}).get("revenue"),
            "gross_margin": gross / sales * 100 if sales > 0 and gross is not None else None,
            "operating_cash_flow": cash / 1e9 if cash is not None else None,
        }
        history.append({"anchor_end": annual["end"], "rows": [row], "missing": []})
    if not history:
        return None
    return {**history[-1], "history": history, "currency": data["currency"], "as_of": data["as_of"],
            "title": f"{data['entity']} · 财务动态", "provider": data["provider"], "single_company": True}


def _supported_filing(url):
    parsed = urlsplit(url)
    paths = {"www.sec.gov": "/Archives/edgar/data/", "static.www.tencent.com": "/uploads/",
             "www1.hkexnews.hk": "/listedco/listconews/sehk/", "www.hkexnews.hk": "/listedco/listconews/sehk/"}
    prefix = paths.get(parsed.netloc)
    return prefix and parsed.scheme == "https" and parsed.path.startswith(prefix)


def peer_dashboard_html(comparison):
    frames = []
    for frame in comparison.get("history") or [comparison]:
        if not frame.get("anchor_end") or not frame["rows"]:
            continue
        rows = []
        for row in frame["rows"]:
            period = row["period"]
            filings = {}
            for window in (period, row.get("prior")):
                if not window:
                    continue
                for filing in window["filings"]:
                    url = filing["url"]
                    if _supported_filing(url):
                        filings.setdefault(url, {"url": url, "filed": filing["filed"],
                                                 "scope": filing["scope"]})
            rows.append({"symbol": row["symbol"], "name": row["name"], "start": period["start"],
                         "end": period["end"], "filings": list(filings.values()),
                         "values": {name: row.get(name) for name in CHART_METRICS}})
        frames.append({"end": frame["anchor_end"], "rows": rows, "missing": frame.get("missing", [])})
    payload = {"frames": frames, "metrics": CHART_METRICS, "currency": comparison.get("currency"),
               "cutoff": comparison.get("as_of"), "single": comparison.get("single_company", False),
               "title": comparison.get("title", "同行财务动态对比"),
               "provider": comparison.get("provider", "SEC Company Facts")}
    template = files("finnews").joinpath("peer_dashboard.html").read_text(encoding="utf-8")
    return template.replace("__DASHBOARD_DATA__", json.dumps(payload, allow_nan=False).replace("<", "\\u003c"))
