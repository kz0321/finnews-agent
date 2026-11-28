import httpx
import pytest

from finnews.market import market_history, search_companies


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
    result = await market_history('0700.HK', transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=payload)))
    assert result['currency'] == 'HKD'
    assert len(result['rows']) == 1
    assert result['as_of'].startswith('2023-11-14')


async def test_directory_outage_is_not_fabricated_company():
    with pytest.raises(httpx.HTTPStatusError):
        await search_companies('Example', transport=httpx.MockTransport(
            lambda request: httpx.Response(429)))
