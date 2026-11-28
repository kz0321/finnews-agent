"""Tencent's audited annual statement snapshots, from its investor relations site."""
from datetime import date

TENCENT_SYMBOLS = frozenset({"0700.HK", "700.HK", "TCEHY", "TCTZF"})
METRICS = {
    "revenue": "Revenues",
    "gross_profit": "Gross profit",
    "operating_profit": "Operating profit",
    "net_income": "Profit for the year",
    "operating_cash_flow": "Net cash flows generated from operating activities",
}

# Consolidated income and cash flow statements, in millions of renminbi.
# The second set of figures is the preceding FY as presented in the same report.
REPORTS = (
    (2023, "2024-04-08", "e95c902973fc282be3b3e285c6245281",
     (609015, 293109, 160074, 118048, 221962), (554552, 238746, 110827, 188709, 146091)),
    (2024, "2025-04-08", "1132b72b565389d1b913aea60a648d73",
     (660257, 349246, 208099, 196467, 258521), (609015, 293109, 160074, 118048, 221962)),
    (2025, "2026-04-09", "62d786fcf3d3c8cb7e54791ee95439ac",
     (751766, 422593, 241562, 229801, 303052), (660257, 349246, 208099, 196467, 258521)),
)


def tencent_financials(symbol, as_of):
    cutoff = date.fromisoformat(str(as_of))
    rows = []
    for year, filed, doc, current, previous in REPORTS:
        if date.fromisoformat(filed) > cutoff:
            continue
        values = {key: value * 1_000_000 for key, value in zip(METRICS, current, strict=True)}
        rows.append({
            **values, "start": f"{year}-01-01", "end": f"{year}-12-31",
            "filed": filed, "currency": "CNY", "basis": "IFRS",
            "url": f"https://static.www.tencent.com/uploads/{filed.replace('-', '/')}/{doc}.pdf",
            "facts": {key: {"tag": label, "value": values[key]} for key, label in METRICS.items()},
            "yoy": {key: (value / prior - 1) * 100
                    for key, value, prior in zip(METRICS, current, previous, strict=True) if prior > 0},
            "net_margin": values["net_income"] / values["revenue"] * 100,
            "cash_conversion": values["operating_cash_flow"] / values["net_income"],
        })
    return {"symbol": symbol, "entity": "腾讯控股", "as_of": str(cutoff), "currency": "CNY",
            "basis": "IFRS", "provider": "腾讯官方投资者关系 · 审核年报快照", "rows": rows,
            "status": "available" if rows else "unavailable",
            "message": "" if rows else "腾讯年报快照从 2023 财年开始。该截止日前暂无已收录年报。"}
