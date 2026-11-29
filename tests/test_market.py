import httpx
import pytest

from finnews.market import market_history, monthly_closes, search_companies


async def test_directory_preserves_listing_identity_and_excludes_funds():
    def handler(request):
        assert request.url.params['q'] == 'Tencent'
        return httpx.Response(200, json={'quotes': [
            {'symbol': '0700.HK', 'longname': 'Tencent', 'quoteType': 'EQUITY', 'exchDisp': 'Hong Kong'},
            {'symbol': 'FUND', 'quoteType': 'ETF'}]})
    rows = await search_companies('腾讯', transport=httpx.MockTransport(handler))
    assert rows == [{'symbol': '0700.HK', 'name': 'Tencent', 'exchange': 'Hong Kong'}]


async def test_quote_preserves_currency_timestamp_and_skips_missing_prices():
    payload = {'chart': {'result': [{'meta': {'currency': 'HKD', 'regularMarketTime': 1700000000,
               'regularMarketPrice': 300}, 'timestamp': [1700000000, 1700086400],
               'indicators': {'quote': [{'close': [300, None], 'volume': [10, None]}]}}]}}
    def handler(request):
        params = request.url.params
        assert params["interval"] == "1d"
        assert 1095 <= (int(params["period2"]) - int(params["period1"])) / 86400 <= 1098
        return httpx.Response(200, json=payload)

    result = await market_history('0700.HK', transport=httpx.MockTransport(handler))
    assert result['currency'] == 'HKD'
    assert len(result['rows']) == 1
    assert result['as_of'].startswith('2023-11-14')
    assert result["monthly"] == [{"month": "2023-11", "date": "2023-11-14", "close": 300}]


def test_monthly_close_uses_the_last_returned_trading_day():
    rows = [{"date": "2025-01-31", "close": 320}, {"date": "2025-02-26", "close": 340},
            {"date": "2025-01-30", "close": 300}, {"date": "2025-02-27", "close": 350}]
    assert monthly_closes(rows) == [
        {"month": "2025-01", "date": "2025-01-31", "close": 320},
        {"month": "2025-02", "date": "2025-02-27", "close": 350},
    ]


async def test_directory_outage_is_not_fabricated_company():
    with pytest.raises(httpx.HTTPStatusError):
        await search_companies('Example', transport=httpx.MockTransport(
            lambda request: httpx.Response(429)))
