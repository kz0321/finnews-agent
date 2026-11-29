"""Cutoff-safe trailing-year peer figures from SEC filings."""
from __future__ import annotations

import asyncio
import math
import re
from datetime import date, timedelta

from .financials import TAGS, _day, fetch_financials

PEERS = {"AAPL": ("MSFT", "GOOGL")}
NAMES = {"AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet"}
METRICS = ("revenue", "gross_profit", "cost_of_revenue", "operating_cash_flow")
CHART_METRICS = {"revenue_growth": ("营收同比", "%"), "gross_margin": ("毛利率", "%"),
                 "operating_cash_flow": ("经营现金流", "十亿美元")}


def comparison_periods(payload, annual):
    """Build TTM values as annual + current FY-to-date − prior FY-to-date.

    Both interim values use the same accession, fiscal duration, currency and
    concept. Revenue tag synonyms may bridge a filing-year taxonomy change.
    """
    years = annual["rows"]
    if not years or annual["basis"] != "us-gaap":
        return []
    cutoff = _day(annual["as_of"])
    currency = annual["currency"]
    cik = str(int(payload["cik"]))
    facts = payload.get("facts", {}).get("us-gaap", {})
    interim = {}
    for metric in METRICS:
        for tag in TAGS["us-gaap"][metric]:
            for item in facts.get(tag, {}).get("units", {}).get(currency, []):
                start, end, filed = (_day(item.get(k)) for k in ("start", "end", "filed"))
                accn, value = item.get("accn", ""), item.get("val")
                if (item.get("form") not in {"10-Q", "10-Q/A"} or not start or not end or not filed
                        or not 78 <= (end - start).days <= 285 or not end <= filed <= cutoff
                        or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accn)
                        or isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)):
                    continue
                interim.setdefault((accn, filed), {}).setdefault((start, end), {}).setdefault(tag, set()).add(value)

    periods = {row["end"]: {
        "start": row["start"], "end": row["end"], "currency": currency, "method": "fiscal_year",
        "facts": {metric: row["facts"][metric] for metric in METRICS if metric in row["facts"]},
        "filings": [{"url": row["url"], "filed": row["filed"], "scope": "annual"}],
    } for row in years}
    for (accn, filed), windows in sorted(interim.items(), key=lambda item: item[0][1]):
        for (start, end), current in windows.items():
            anchor = next((row for row in reversed(years)
                           if _day(row["end"]) + timedelta(days=1) == start), None)
            if not anchor:
                continue
            annual_start = _day(anchor["start"])
            previous = [(p_end, tags) for (p_start, p_end), tags in windows.items()
                        if p_start == annual_start and 350 <= (end - p_end).days <= 380
                        and abs((end - start).days - (p_end - p_start).days) <= 8]
            if len(previous) != 1:
                continue
            prev_end, prior = previous[0]
            values = {}
            for metric in METRICS:
                fact = anchor["facts"].get(metric)
                if not fact:
                    continue
                tags = TAGS["us-gaap"]["revenue"] if metric == "revenue" else (fact["tag"],)
                for tag in tags:
                    latest, earlier = current.get(tag, set()), prior.get(tag, set())
                    if len(latest) == len(earlier) == 1:
                        latest_value, earlier_value = next(iter(latest)), next(iter(earlier))
                        values[metric] = {"tag": tag, "annual_tag": fact["tag"],
                                          "value": fact["value"] + latest_value - earlier_value,
                                          "annual": fact["value"], "current_ytd": latest_value,
                                          "prior_ytd": earlier_value}
                        break
            key = str(end)
            existing = periods.get(key, {})
            if values and existing.get("method") != "fiscal_year" and len(values) >= len(existing.get("facts", {})):
                periods[key] = {
                    "start": str(prev_end + timedelta(days=1)), "end": key, "currency": currency,
                    "method": "rolling", "facts": values,
                    "filings": [{"url": anchor["url"], "filed": anchor["filed"], "scope": "annual"},
                        {"url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{accn}-index.html",
                         "filed": str(filed), "scope": "interim"}],
                }
    return sorted(periods.values(), key=lambda row: row["end"])


async def fetch_comparison(symbol, as_of, *, cache_dir=None, transport=None, company_name=None,
                           include_official_reports=True):
    tickers = (symbol, *PEERS.get(symbol, ()))
    company, *peers = await asyncio.gather(*(fetch_financials(
        ticker, as_of, cache_dir=cache_dir, transport=transport,
        include_comparison_periods=len(tickers) > 1, include_disclosures=ticker == symbol,
        company_name=company_name if ticker == symbol else None) for ticker in tickers))
    if peers:
        company["peer_comparison"] = build_peer_comparison(company, peers)
    company.pop("comparison_periods", None)
    cutoff = _day(as_of)
    if include_official_reports and company_name and cutoff and not any(
        row["months"] < 12 and (cutoff - _day(row["filed"])).days <= 185 for row in company.get("disclosures", [])
    ):
        from .collect import find_official_financial_reports
        from .financial_pdf import read_financial_summaries
        reports = await find_official_financial_reports({"symbol": symbol, "name": company_name}, cutoff)
        if reports:
            try:
                async with asyncio.timeout(15):
                    additional = await read_financial_summaries(reports, cutoff)
            except TimeoutError:
                additional = []
            disclosures = company.setdefault("disclosures", [])
            saved = {(row["start"], row["end"], row["currency"]) for row in disclosures}
            for row in additional:
                key = (row["start"], row["end"], row["currency"])
                currency = company.get("currency")
                if (not currency or row["currency"] == currency) and key not in saved:
                    disclosures.append(row)
                    saved.add(key)
            available = {row["url"]: row["filed"] for row in additional}
            company["official_reports"] = sorted([
                {**report, "filed": available.get(report["url"], report["filed"])}
                for report in reports if report["url"] in available or report["filed"] or cutoff >= date.today()
            ], key=lambda row: row["filed"] or "", reverse=True)
    return company


def build_peer_comparison(company, peers):
    currency = company.get("currency")
    companies = [company, *peers]
    history = [_aligned_period(companies, row["end"], currency) for row in company.get("rows", [])]
    latest = history[-1] if history else _aligned_period(companies, None, currency)
    return {**latest, "currency": currency, "history": history, "as_of": company["as_of"]}


def _aligned_period(companies, anchor, currency):
    comparison = {"anchor_end": anchor, "rows": [], "missing": []}
    anchor_date = _day(anchor)
    for data in companies:
        periods = data.get("comparison_periods", [])
        current = min((row for row in periods if anchor_date and row["currency"] == currency
                       and abs((_day(row["end"]) - anchor_date).days) <= 7),
                      key=lambda row: (abs((_day(row["end"]) - anchor_date).days),
                                       -len(row["facts"])), default=None)
        ticker = data["symbol"]
        if not current:
            comparison["missing"].append(ticker)
            continue
        prior = max((row for row in periods if row["currency"] == currency and row["end"] < current["end"]
                     and 1 <= (_day(current["start"]) - _day(row["end"])).days <= 8),
                    key=lambda row: row["end"], default=None)
        facts = current["facts"]
        row = {"symbol": ticker, "name": NAMES.get(ticker, ticker), "period": current, "prior": prior,
               **dict.fromkeys(CHART_METRICS)}
        sales = facts.get("revenue", {}).get("value", 0)
        prior_sales = prior["facts"].get("revenue", {}).get("value", 0) if prior else 0
        if sales > 0 and prior_sales > 0:
            row["revenue_growth"] = (sales / prior_sales - 1) * 100
        if sales > 0 and "gross_profit" in facts:
            row["gross_margin"] = facts["gross_profit"]["value"] / sales * 100
        elif sales > 0 and "cost_of_revenue" in facts:
            row["gross_margin"] = (sales - facts["cost_of_revenue"]["value"]) / sales * 100
        if "operating_cash_flow" in facts:
            row["operating_cash_flow"] = facts["operating_cash_flow"]["value"] / 1e9
        comparison["rows"].append(row)
    return comparison


def peer_markdown(data):
    comparison = data.get("peer_comparison")
    if not comparison:
        return ""
    lines = ["## 同行同期财务对比", "",
             f"以 Apple 财年末 {comparison['anchor_end'] or '待确认'} 为对齐点。各公司为相差最多 7 天的过去 12 个月、"
             f"{comparison['currency'] or '待确认'} 合并报表。Microsoft 对照电脑生态与软件服务，Alphabet 对照移动生态与数字服务。"
             "产品组合不同，集团毛利率与现金流规模反映各自的收入结构。", "",
             "| 公司 | 过去 12 个月截至 | 营收同比 | 毛利率 | 经营现金流（十亿美元） | 披露来源 |",
             "| --- | --- | ---: | ---: | ---: | --- |"]
    for row in comparison["rows"]:
        current = row["period"]
        filings = list(dict.fromkeys(f["url"] for period in (current, row["prior"]) if period
                                     for f in period["filings"]))
        links = " · ".join(f"[SEC 申报 {i}]({url})" for i, url in enumerate(filings, 1))
        values = ["—" if row[key] is None else f"{row[key]:+,.1f}%" if key == "revenue_growth"
                  else f"{row[key]:,.1f}%" if key == "gross_margin" else f"{row[key]:,.1f}" for key in CHART_METRICS]
        lines.append(f"| {row['name']} ({row['symbol']}) | {current['end']} | " + " | ".join(values) + f" | {links} |")
    by_symbol = {row["symbol"]: row for row in comparison["rows"]}
    apple = by_symbol.get("AAPL")
    if apple and all(apple[key] is not None for key in CHART_METRICS):
        for ticker in PEERS["AAPL"]:
            peer = by_symbol.get(ticker)
            if not peer or any(peer[key] is None for key in CHART_METRICS):
                continue
            growth = apple["revenue_growth"] - peer["revenue_growth"]
            margin = apple["gross_margin"] - peer["gross_margin"]
            cash = apple["operating_cash_flow"] - peer["operating_cash_flow"]
            lines += ["", f"相对 {peer['name']}，Apple 营收同比差 {growth:+.1f} 个百分点，"
                      f"毛利率差 {margin:+.1f} 个百分点，经营现金流差 {cash:+.1f} 十亿美元。"]
    if comparison["missing"]:
        lines += ["", "同一窗口内缺少可对齐报表的公司为 " + "、".join(comparison["missing"]) + "。"]
    lines += ["", "营收同比使用前一个可对齐的 12 个月。毛利率为披露毛利除以营收，缺少毛利时以营收减已披露营业成本计算。"
              "跨财年的过去 12 个月用上个完整财年加本财年至今、再减上年同期。", ""]
    return "\n".join(lines)
