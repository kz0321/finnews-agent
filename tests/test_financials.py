import copy
from datetime import date
from types import SimpleNamespace

import httpx
from streamlit.testing.v1 import AppTest

from finnews.dashboard import timeline_html
from finnews.financial_pdf import parse_financial_summary
from finnews.financials import fetch_financials, financial_markdown, normalize_disclosures, normalize_facts
from finnews.peers import comparison_periods


def fact(value, year=2024, **kwargs):
    return {"start": f"{year}-01-01", "end": f"{year}-12-31", "val": value,
            "filed": f"{year+1}-02-01", "accn": f"0000000001-{str(year+1)[2:]}-000001",
            "form": "10-K", **kwargs}


def payload():
    values = {"RevenueFromContractWithCustomerExcludingAssessedTax": (100e6, 120e6),
              "OperatingIncomeLoss": (30e6, 35e6), "NetIncomeLoss": (20e6, 24e6),
              "NetCashProvidedByUsedInOperatingActivities": (25e6, 18e6),
              "PaymentsToAcquirePropertyPlantAndEquipment": (5e6, 8e6)}
    return {"cik": 1, "entityName": "Example", "facts": {"us-gaap": {
        tag: {"units": {"USD": [fact(a, 2023), fact(b, 2024)]}} for tag, (a, b) in values.items()}}}


def test_annual_alignment_cash_bridge_and_growth():
    data = normalize_facts(payload(), "EX", "2025-03-01")
    latest = data["rows"][-1]
    assert latest["revenue"] == 120e6
    assert latest["free_cash_flow"] == 10e6
    assert latest["net_margin"] == 20
    assert latest["cash_conversion"] == .75
    assert round(latest["yoy"]["revenue"]) == 20
    assert round(latest["yoy"]["operating_cash_flow"]) == -28
    assert "120.0" in financial_markdown(data)
    assert "财报" in financial_markdown(data)


def test_trailing_period_uses_two_interims_from_the_same_filing():
    p = payload()
    tags = p["facts"]["us-gaap"]
    for metric, previous, current in (
            ("Revenues", 28e6, 35e6), ("NetCashProvidedByUsedInOperatingActivities", 4e6, 9e6)):
        items = tags.setdefault(metric, {"units": {"USD": []}})["units"]["USD"]
        items += [{"start": f"{year}-01-01", "end": f"{year}-03-31", "val": amount, "form": "10-Q",
                   "filed": "2025-05-01", "accn": "0000000001-25-000010"}
                  for year, amount in ((2024, previous), (2025, current))]
    annual = normalize_facts(p, "EX", "2025-05-30")
    trailing = comparison_periods(p, annual)[-1]
    assert trailing["start"] == "2024-04-01"
    assert trailing["end"] == "2025-03-31"
    assert trailing["facts"]["revenue"]["value"] == 127e6
    assert trailing["facts"]["operating_cash_flow"]["value"] == 23e6
    assert len(trailing["filings"]) == 2
    before_filing = normalize_facts(p, "EX", "2025-04-30")
    assert comparison_periods(p, before_filing)[-1]["end"] == "2024-12-31"
    tags["Revenues"]["units"]["USD"][0]["accn"] = "0000000001-24-000001"
    assert "revenue" not in comparison_periods(p, annual)[-1]["facts"]


def test_cutoff_excludes_future_restatements_and_quarters():
    p = payload()
    items = p["facts"]["us-gaap"]["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"]
    items += [fact(999e6, filed="2026-02-01", accn="0000000001-26-000001"),
              fact(111e6, start="2024-10-01"), fact(222e6, start="2024-07-01", form="10-Q")]
    data = normalize_facts(p, "EX", "2025-03-01")
    assert data["rows"][-1]["revenue"] == 120e6
    early = normalize_facts(p, "EX", "2024-12-31")
    assert len(early["rows"]) == 1
    assert early["rows"][0]["end"] == "2023-12-31"


def test_missing_capex_never_becomes_zero_or_cross_filing_free_cash():
    p = payload()
    items = p["facts"]["us-gaap"]["PaymentsToAcquirePropertyPlantAndEquipment"]["units"]["USD"]
    items[-1]["accn"] = "0000000001-24-000002"
    items[-1]["filed"] = "2025-01-31"
    row = normalize_facts(p, "EX", "2025-03-01")["rows"][-1]
    assert "capex" not in row
    assert "free_cash_flow" not in row


def test_zero_negative_base_and_missing_year_have_no_misleading_growth():
    p = payload()
    p["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"][0]["val"] = -2e6
    p["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"][0]["val"] = 0
    row = normalize_facts(p, "EX", "2025-03-01")["rows"][-1]
    assert "net_income" not in row["yoy"]
    assert "operating_cash_flow" not in row["yoy"]
    for tag in p["facts"]["us-gaap"].values():
        tag["units"]["USD"][0].update(start="2022-01-01", end="2022-12-31")
    assert not normalize_facts(p, "EX", "2025-03-01")["rows"][-1]["yoy"]


def test_currency_separation_and_ambiguous_duplicate_excluded():
    p = payload()
    for tag in p["facts"]["us-gaap"].values():
        tag["units"]["JPY"] = [fact(1000e6, 2022)]
    tag = p["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
    tag.append(fact(123e6))
    data = normalize_facts(p, "EX", "2025-03-01")
    assert data["currency"] == "USD"
    assert len(data["rows"]) == 2
    assert "net_income" not in data["rows"][-1]
    assert "cash_conversion" not in data["rows"][-1]


async def test_directory_resolution_no_six_company_limit_and_cache(tmp_path):
    calls = []

    def response(request):
        calls.append(str(request.url))
        if "company_tickers" in str(request.url):
            return httpx.Response(200, json={"0": {"ticker": "EX", "cik_str": 1}})
        return httpx.Response(200, json=payload())

    for _ in range(2):
        result = await fetch_financials("EX", "2025-03-01", cache_dir=tmp_path,
                                        transport=httpx.MockTransport(response))
        assert len(result["rows"]) == 2
    assert len(calls) == 2
    result = await fetch_financials("9999.HK", "2025-03-01", cache_dir=tmp_path,
                                    transport=httpx.MockTransport(response))
    assert result["status"] == "unavailable" and not result["rows"]


async def test_tencent_uses_own_cny_filings_and_respects_cutoff():
    result = await fetch_financials("0700.HK", "2026-04-09")
    assert result["symbol"] == "0700.HK" and result["currency"] == "CNY"
    assert [row["end"] for row in result["rows"]] == ["2023-12-31", "2024-12-31", "2025-12-31"]
    assert result["rows"][-1]["operating_cash_flow"] == 303_052_000_000
    assert "hkexnews.hk/listedco" in result["rows"][-1]["url"]
    earlier = await fetch_financials("TCEHY", "2026-04-08")
    assert earlier["symbol"] == "TCEHY" and earlier["rows"][-1]["end"] == "2024-12-31"


async def test_sec_failure_does_not_fabricate_financials():
    result = await fetch_financials("EX", "2025-03-01", transport=httpx.MockTransport(
        lambda request: httpx.Response(403)))
    assert not result["rows"]
    assert result["error_type"] == "HTTPStatusError"


def test_timeline_exposes_all_dates_and_escapes_material():
    query = SimpleNamespace(source_ids=["a", "b", "future"], company="EX", as_of=date(2025, 1, 3))
    record = SimpleNamespace(checks=[], brief=None, query=query)
    a = SimpleNamespace(published_at=date(2025, 1, 1), source_kind="official", publisher="example.com",
                        id="a", company="EX", title="<script>attack</script>", text="Release", date_status="verified",
                        url="https://example.com/a")
    b = copy.copy(a)
    b.published_at, b.id, b.url = date(2025, 1, 2), "b", "javascript:alert(1)"
    future = copy.copy(a)
    future.published_at, future.id = date(2025, 2, 1), "future"
    html = timeline_html(record, [b, a, future], [])
    assert "2025-02-01" not in html
    assert html.index("2025-01-01") < html.index("2025-01-02")
    assert "javascript:" not in html and "<script>" not in html
    assert "&lt;script&gt;" in html and "↓" in html


def test_financial_dashboard_renders_true_comparisons_and_empty_selection():
    data = normalize_facts(payload(), "EX", "2025-03-01")
    app = AppTest.from_string("from finnews.dashboard import render_financials\n"
                             f"render_financials({data!r})").run()
    assert not app.exception
    assert len(app.metric) == 4
    assert len(app.get("arrow_vega_lite_chart")) == 5
    assert len(app.dataframe) == 2
    app.multiselect[0].set_value([]).run()
    assert not app.exception
    assert len(app.metric) == 0



async def test_tencent_recent_disclosures_separate_quarter_and_cumulative_cash_flow():
    inclusive = await fetch_financials("0700.HK", date(2026, 11, 18))
    prior = await fetch_financials("0700.HK", date(2026, 11, 17))
    assert all(item["filed"] < "2026-11-18" for item in prior["disclosures"])
    quarter, cumulative = [item for item in inclusive["disclosures"] if item["filed"] == "2026-11-18"]
    assert (quarter["months"], quarter["start"], quarter["revenue"]) == (3, "2026-07-01", 207_336_000_000)
    assert "operating_cash_flow" not in quarter
    assert (cumulative["months"], cumulative["operating_cash_flow"]) == (9, 156_713_000_000)
    assert quarter["url"] == cumulative["url"]


async def test_overseas_listing_uses_uniquely_matched_issuer_and_keeps_market_symbol():
    directory = {"0": {"ticker": "EX", "title": "EXAMPLE MOTOR CORP/", "cik_str": 1},
                 "1": {"ticker": "OTHER", "title": "EXAMPLE INDUSTRIES CORP", "cik_str": 2}}

    def route(request):
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json=directory)
        assert request.url.path.endswith("CIK0000000001.json")
        return httpx.Response(200, json=payload())

    transport = httpx.MockTransport(route)
    result = await fetch_financials("1234.T", date(2025, 3, 1), company_name="Example Motor Corporation",
                                    transport=transport)
    assert result["symbol"] == "1234.T" and result["rows"]
    directory["2"] = {"ticker": "EX2", "title": "EXAMPLE MOTOR CORPORATION", "cik_str": 3}
    ambiguous = await fetch_financials("1234.T", date(2025, 3, 1), company_name="Example Motor Corporation",
                                       transport=transport)
    assert ambiguous["rows"] == []


def test_disclosures_keep_reported_quarter_and_ytd_as_distinct_periods():
    company = payload()
    items = company["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"]
    for start, value in [("2025-01-01", 11_000_000), ("2025-04-01", 6_000_000), ("2024-01-01", 9_000_000)]:
        items.append({"start": start, "end": start[:4] + "-06-30", "val": value,
                      "accn": "0000000001-25-000003", "filed": "2025-07-26", "form": "10-Q"})
    items.append({**items[-2], "filed": "2025-09-15", "val": 99_000_000})
    rows = normalize_disclosures(company, date(2025, 10, 1))
    intervals = [(r["filed"], r["months"], r["operating_cash_flow"]) for r in rows if r["months"] != 12]
    assert intervals == [("2025-07-26", 6, 11_000_000), ("2025-07-26", 3, 6_000_000)]


def test_ifrs_pdf_summary_uses_own_period_and_cash_flow_column():
    cover = "IFRS Accounting Standards\n(April 1, 2026 through September 30, 2026)"
    income = """November 5, 2026
(1) Consolidated financial results
Sales revenues  Operating income  Income before  Net income
Million yen  %  Million yen  %  Million yen  %  Million yen
FY2027 first half  26,962  9.5  2,191  9.2  2,954  19.2  2,305
"""
    cash = """Unaudited Condensed Consolidated Statement of Cash Flows
Yen in millions
September 30, 2025                      September 30, 2026
Net cash provided by (used in) operating activities  2,944  1,603
"""
    pages = [cover, income, "", cash]
    row = parse_financial_summary(pages, date(2026, 11, 5), "https://example.test/report.pdf")
    assert row["months"] == 6 and row["end"] == "2026-09-30"
    assert row["revenue"] == 26_962_000_000 and row["net_income"] == 2_305_000_000
    assert row["operating_cash_flow"] == 1_603_000_000
    assert parse_financial_summary(pages, date(2026, 11, 4), row["url"]) is None
