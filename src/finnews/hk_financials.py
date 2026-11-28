"""Tencent consolidated financial snapshots from its HKEX filings."""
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
    (2023, "2024-04-08", "2024040801822",
     (609015, 293109, 160074, 118048, 221962), (554552, 238746, 110827, 188709, 146091)),
    (2024, "2025-04-08", "2025040800667",
     (660257, 349246, 208099, 196467, 258521), (609015, 293109, 160074, 118048, 221962)),
    (2025, "2026-04-09", "2026040901231",
     (751766, 422593, 241562, 229801, 303052), (660257, 349246, 208099, 196467, 258521)),
)


# HKEX filing ID, quarter end, quarterly income statement, and year-to-date
# financial statement. Values follow METRICS in millions of RMB. Only the first
# quarter has the same cash-flow period as the standalone quarter.
INTERIM_REPORTS = (
    ("2024051400293", "2024-03-31", (159501, 83870, 52556, 42651), (159501, 83870, 52556, 42651, 72350)),
    ("2024081400282", "2024-06-30", (161117, 85895, 50732, 48366), (320618, 169765, 103288, 91017, 126458)),
    ("2024111300327", "2024-09-30", (167193, 88828, 53333, 53983), (487811, 258593, 156621, 145000, 204475)),
    ("2025051400273", "2025-03-31", (180022, 100493, 57566, 49725), (180022, 100493, 57566, 49725, 76889)),
    ("2025081300261", "2025-06-30", (184504, 105013, 60104, 56044), (364526, 205506, 117670, 105769, 151265)),
    ("2025111300286", "2025-09-30", (192869, 108798, 63554, 64943), (557395, 314304, 181224, 170712, 236577)),
    ("2026051300334", "2026-03-31", (196458, 111265, 67375, 59392), (196458, 111265, 67375, 59392, 101351)),
    ("2026081200296", "2026-06-30", (204785, 118433, 67276, 57977), (401243, 229698, 134651, 117369, 154061)),
    ("2026111800448", "2026-09-30", (207336, 115911, 59147, 65139), (608579, 345609, 193798, 182508, 156713)),
)


def _hkex_pdf(doc):
    return f"https://www1.hkexnews.hk/listedco/listconews/sehk/{doc[:4]}/{doc[4:8]}/{doc}.pdf"


def _interim_disclosures(cutoff):
    for doc, end, quarterly, cumulative in INTERIM_REPORTS:
        filed = date(int(doc[:4]), int(doc[4:6]), int(doc[6:8]))
        if filed > cutoff:
            continue
        year, month = int(end[:4]), int(end[5:7])
        periods = [(date(year, 1, 1), month, cumulative)]
        if month > 3:
            periods.insert(0, (date(year, month - 2, 1), 3, quarterly))
        for start, months, figures in periods:
            values = {key: value * 1_000_000 for key, value in zip(METRICS, figures)}
            yield {**values, "start": str(start), "end": end, "filed": str(filed),
                   "months": months, "currency": "CNY", "basis": "IFRS", "url": _hkex_pdf(doc)}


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
            "url": _hkex_pdf(doc), "months": 12,
            "facts": {key: {"tag": label, "value": values[key]} for key, label in METRICS.items()},
            "yoy": {key: (value / prior - 1) * 100
                    for key, value, prior in zip(METRICS, current, previous, strict=True) if prior > 0},
            "net_margin": values["net_income"] / values["revenue"] * 100,
            "cash_conversion": values["operating_cash_flow"] / values["net_income"],
        })
    disclosures = sorted([*rows, *_interim_disclosures(cutoff)], key=lambda item: (item["filed"], item["months"]))
    return {"symbol": symbol, "entity": "腾讯控股", "as_of": str(cutoff), "currency": "CNY",
            "basis": "IFRS", "provider": "腾讯控股 · 港交所披露", "rows": rows, "disclosures": disclosures,
            "status": "available" if rows else "unavailable",
            "message": "" if rows else "腾讯年报快照从 2023 财年开始。该截止日前暂无已收录年报。"}
