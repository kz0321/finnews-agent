"""Annual statement comparisons from entity-wide SEC XBRL, never news numerals.

One row uses one currency, duration and filing accession. Missing tags stay missing.
Historical cutoffs apply to filing dates, including later comparative restatements.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import httpx

from .hk_financials import TENCENT_SYMBOLS, tencent_financials

LABELS = {"revenue": "营业收入", "operating_profit": "营业利润", "net_income": "净利润",
          "operating_cash_flow": "经营现金流", "capex": "资本开支", "free_cash_flow": "自由现金流"}
# Ordered synonyms only; no gross profit / EBITDA / EPS substitution.
TAGS = {
    "us-gaap": {
        "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax",
                    "Revenues", "SalesRevenueNet"),
        "operating_profit": ("OperatingIncomeLoss",),
        "net_income": ("NetIncomeLoss", "ProfitLoss"),
        "gross_profit": ("GrossProfit",),
        "cost_of_revenue": ("CostOfRevenue",),
        "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
        "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    },
    "ifrs-full": {
        "revenue": ("Revenue",), "operating_profit": ("ProfitLossFromOperatingActivities",),
        "net_income": ("ProfitLoss",), "operating_cash_flow": ("CashFlowsFromUsedInOperatingActivities",),
        "capex": ("PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",),
    },
}


def _day(value):
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError):
        return None


ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}
INTERIM_FORMS = {"10-Q", "10-Q/A", "6-K", "6-K/A"}
PERIOD_LENGTHS = {3: (75, 110), 6: (160, 205), 9: (250, 295), 12: (350, 380)}


def _filing_rows(payload, cutoff, *, include_interim=False):
    groups = {}
    for taxonomy, definitions in TAGS.items():
        for metric, tags in definitions.items():
            for priority, tag in enumerate(tags):
                for currency, items in payload.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).items():
                    if not re.fullmatch(r"[A-Z]{3}", currency):
                        continue
                    for item in items:
                        start, end, filed = (_day(item.get(k)) for k in ("start", "end", "filed"))
                        value, accession = item.get("val"), item.get("accn", "")
                        if (not start or not end or not filed or filed > cutoff or end > filed
                                or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession)
                                or isinstance(value, bool) or not isinstance(value, (float, int))
                                or not math.isfinite(value) or (metric == "capex" and value < 0)):
                            continue
                        form = item.get("form")
                        duration = (end - start).days
                        months = next((months for months, (low, high) in PERIOD_LENGTHS.items()
                                       if low <= duration <= high), None)
                        if not (months == 12 and form in ANNUAL_FORMS
                                or include_interim and months in (3, 6, 9) and form in INTERIM_FORMS):
                            continue
                        if include_interim and (cutoff.year * 12 + cutoff.month - filed.year * 12 - filed.month >= 36
                                                or (filed - end).days > 185):
                            continue
                        key = (str(start), str(end), currency, accession, str(filed), taxonomy, months, form)
                        candidates = groups.setdefault(key, {}).setdefault(metric, [])
                        candidates.append((priority, value, tag))
    cik = str(int(payload["cik"]))
    for key, metrics in groups.items():
        start, end, currency, accession, filed, taxonomy, months, form = key
        row = {"start": start, "end": end, "currency": currency, "filed": filed,
               "accession": accession, "basis": taxonomy, "facts": {}, "months": months, "form": form,
               "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.html"}
        for metric, candidates in metrics.items():
            rank = min(x[0] for x in candidates)
            best = [x for x in candidates if x[0] == rank]
            if len({x[1] for x in best}) != 1:
                continue  # Ambiguous contexts are not safe chart inputs.
            row[metric] = best[0][1]
            row["facts"][metric] = {"tag": best[0][2], "value": best[0][1]}
        if not any(k in row for k in ("revenue", "net_income", "operating_cash_flow")):
            continue
        yield row


def normalize_facts(payload, symbol, as_of, *, max_years=5):
    """Select annual facts published by as_of; do not infer quarters from YTD."""
    cutoff = _day(as_of)
    if cutoff is None:
        raise ValueError("Invalid financial cutoff")
    periods = {}
    for row in _filing_rows(payload, cutoff):
        end, currency, taxonomy, filed = (row[key] for key in ("end", "currency", "basis", "filed"))
        period_key = (end, currency, taxonomy)
        previous = periods.get(period_key)
        if previous is None or (filed, len(row["facts"])) > (previous["filed"], len(previous["facts"])):
            periods[period_key] = row
    candidates = list(periods.values())
    # Do not combine a switch of accounting basis/currency in one comparison.
    anchor = max(candidates, key=lambda r: (r["end"], "revenue" in r, len(r["facts"])), default=None)
    rows = sorted([r for r in candidates if anchor and r["currency"] == anchor["currency"]
                   and r["basis"] == anchor["basis"]], key=lambda r: r["end"])[-max_years:]
    for i, row in enumerate(rows):
        if "operating_cash_flow" in row and "capex" in row:
            row["free_cash_flow"] = row["operating_cash_flow"] - row["capex"]
        if row.get("revenue", 0) > 0 and "net_income" in row:
            row["net_margin"] = row["net_income"] / row["revenue"] * 100
        if row.get("net_income", 0) > 0 and "operating_cash_flow" in row:
            row["cash_conversion"] = row["operating_cash_flow"] / row["net_income"]
        previous = rows[i - 1] if i else None
        row["yoy"] = {}
        # Adjacent comparable fiscal years only, not gaps or overlapping periods.
        if previous and 350 <= (_day(row["end"]) - _day(previous["end"])).days <= 380 and (
                0 <= (_day(row["start"]) - _day(previous["end"])).days <= 7):
            for metric in LABELS:
                inputs = ("operating_cash_flow", "capex") if metric == "free_cash_flow" else (metric,)
                same_tags = all(row["facts"].get(k, {}).get("tag") == previous["facts"].get(k, {}).get("tag")
                                for k in inputs)
                if metric in row and previous.get(metric, 0) > 0 and same_tags:
                    row["yoy"][metric] = (row[metric] / previous[metric] - 1) * 100
    return {"symbol": symbol, "entity": payload.get("entityName", symbol), "as_of": str(cutoff),
            "provider": "SEC Company Facts", "currency": anchor["currency"] if anchor else None,
            "basis": anchor["basis"] if anchor else None, "rows": rows,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "status": "available" if rows else "unavailable",
            "message": "" if rows else "截止日内没有可对齐的标准年度财务数据。"}


def normalize_disclosures(payload, as_of, *, currency=None, basis=None):
    """Keep the first substantive release per actual reporting window."""
    cutoff = _day(as_of)
    if cutoff is None:
        raise ValueError("Invalid financial cutoff")
    candidates = sorted(_filing_rows(payload, cutoff, include_interim=True),
                        key=lambda item: (item["filed"], -len(item["facts"]), item["accession"]))
    if not candidates:
        return []
    anchor = max(candidates, key=lambda item: (item["end"], "revenue" in item, len(item["facts"])))
    currency, basis = currency or anchor["currency"], basis or anchor["basis"]
    by_period = {}
    for row in candidates:
        if row["currency"] != currency or row["basis"] != basis:
            continue
        key = (row["start"], row["end"], row["currency"], row["basis"])
        by_period.setdefault(key, row)
    return list(by_period.values())


def _issuer_name(value):
    parts = re.findall(r"[a-z0-9]+", value.casefold())
    while parts and parts[-1] in {"inc", "corporation", "corp", "co", "company", "limited", "ltd",
                                  "plc", "adr", "ads", "sa", "ag", "nv", "se"}:
        parts.pop()
    return " ".join(parts)


def _directory_match(directory, symbol, company_name):
    listings = directory.values()
    direct = next((row for row in listings if row.get("ticker", "").upper()
                   == symbol.upper().replace(".", "-")), None)
    if direct or not company_name:
        return direct
    issuer = _issuer_name(company_name)
    if not issuer:
        return None
    same_entity = {row["cik_str"]: row for row in listings if _issuer_name(row.get("title", "")) == issuer}
    if len(same_entity) == 1:
        return next(iter(same_entity.values()))
    return None


async def fetch_financials(symbol, as_of, *, cache_dir=None, transport=None, include_comparison_periods=False,
                           include_disclosures=True, company_name=None):
    """Fetch statements for the selected issuer and preserve the reporting cutoff."""
    if symbol.upper() in TENCENT_SYMBOLS:
        return tencent_financials(symbol, as_of)
    headers = {"User-Agent": os.getenv("SEC_USER_AGENT", "FinNewsResearch/1.0 academic-course-project"),
               "Accept": "application/json"}
    cache = Path(cache_dir) / "financial-cache" if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    async def read_json(client, url, name):
        path = cache / name if cache else None
        if path and path.exists() and time.time() - path.stat().st_mtime < 21600:
            try:
                return json.loads(path.read_text())
            except (ValueError, OSError):
                pass
        response = await client.get(url)
        response.raise_for_status()
        payload = response.json()
        if path:
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(payload))
            temporary.replace(path)
        return payload

    unavailable = {"symbol": symbol, "as_of": str(as_of), "rows": [], "status": "unavailable"}
    try:
        async with httpx.AsyncClient(headers=headers, timeout=25, transport=transport) as client:
            directory = await read_json(client, "https://www.sec.gov/files/company_tickers.json", "tickers.json")
            match = _directory_match(directory, symbol, company_name)
            if not match:
                return {**unavailable, "message": "该代码目前没有可用的年度财务来源，仍可使用行情和原文研究。"}
            cik = int(match["cik_str"])
            payload = await read_json(client, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                                      f"{cik}.json")
            result = normalize_facts(payload, symbol, as_of, max_years=6 if include_comparison_periods else 5)
            if include_disclosures:
                result["disclosures"] = normalize_disclosures(
                    payload, as_of, currency=result["currency"], basis=result["basis"])
            if include_comparison_periods:
                from .peers import comparison_periods
                result["comparison_periods"] = comparison_periods(payload, result)
                result["rows"] = result["rows"][-5:]
            return result
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        return {**unavailable, "message": "监管财务数据暂不可用，可稍后重试；本次报告仍可使用原文资料。",
                "error_type": type(exc).__name__}


def financial_observations(data):
    rows = data.get("rows", [])
    if not rows:
        return []
    latest = rows[-1]
    unit = data["currency"] + " 百万"
    observations = []
    for metric in ("revenue", "net_income", "operating_cash_flow", "free_cash_flow"):
        if metric not in latest:
            continue
        text = f"截至 {latest['end']} 的完整财年，{LABELS[metric]}为 {latest[metric] / 1e6:,.1f} {unit}"
        if metric in latest["yoy"]:
            text += f"，同比 {latest['yoy'][metric]:+.1f}%"
        observations.append(text + "。")
    if "net_margin" in latest:
        observations.append(f"本财年净利率为 {latest['net_margin']:.1f}%（净利润 / 营业收入）。")
    growth = latest["yoy"]
    if all(k in growth for k in ("revenue", "net_income", "operating_cash_flow")):
        observations.append(f"同一财年横向看：收入同比 {growth['revenue']:+.1f}%，净利润同比 "
                            f"{growth['net_income']:+.1f}%，经营现金流同比 {growth['operating_cash_flow']:+.1f}%。"
                            "三者的差异应结合利润表与现金流附注解释，不能仅凭收入增长推断现金创造能力同步改善。")
    if len(rows) > 1 and "net_margin" in latest and "net_margin" in rows[-2] and all(
            k in growth for k in ("revenue", "net_income")):
        observations.append(f"与相邻上一财年相比，净利率变动 {latest['net_margin'] - rows[-2]['net_margin']:+.1f} 个百分点。")
    if "cash_conversion" in latest:
        observations.append(f"经营现金流为净利润的 {latest['cash_conversion']:.2f} 倍；这是现金转化指标，需结合营运资本变动理解，不能单独判断盈利质量。")
    if "operating_cash_flow" in latest and "net_income" in latest:
        difference = (latest["operating_cash_flow"] - latest["net_income"]) / 1e6
        observations.append(f"经营现金流与净利润相差 {difference:+,.1f} {unit}。差额的原因需核对折旧、股权激励与营运资本附注，本表不推断因果。")
    missing = [LABELS[k] for k in ("revenue", "net_income", "operating_cash_flow", "capex") if k not in latest]
    if missing:
        observations.append("本财年缺少可对齐的标准披露：" + "、".join(missing) + "；不以零代替。")
    return observations


def financial_markdown(data, chinese=True):
    if not data:
        return ""
    if not data.get("rows"):
        return "## 年度财务资料\n\n" + data.get("message", "暂无可用年度数据。") + "\n"
    lines = ["## 年度财务对比" if chinese else "## Annual financial comparison", "",
             f"{data['entity']} · {data['currency']} {'百万' if chinese else 'millions'} · {data['basis']}",
             f"仅包含 {data['as_of']} 前已提交的完整年度数据。同一行使用同一财报、币种及期间；后续重述只在截止日前已披露时纳入。", "",
             "| 财年起止 | 营业收入 | 营业利润 | 净利润 | 经营现金流 | 资本开支 | 自由现金流 | 财报 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in data["rows"]:
        values = [f"{row[k] / 1e6:,.1f}" if k in row else "—" for k in LABELS]
        lines.append(f"| {row['start']} → {row['end']} | " + " | ".join(values)
                     + f" | [提交于 {row['filed']}]({row['url']}) |")
    lines += ["", "自由现金流 = 经营现金流 − 购置物业、厂房和设备的现金支出；不是公司调整后自由现金流，亦不扣除并购、无形资产等其他投资。缺失值不视为零。同比仅对连续完整财年且上期大于零时计算。", "",
              "### 财务读数与待核实的问题", ""]
    lines += [f"- {text} [财报]({data['rows'][-1]['url']})" for text in financial_observations(data)]
    lines += ["", "这些年度数据作为经营背景，独立于近期新闻窗口；增长原因、业务分部、最新季度和管理层指引见后续带原文引用的研究结论。", ""]
    return "\n".join(lines)
