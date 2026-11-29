"""Multi-query, tiered source collection with original-text extraction."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from .models import COMPANIES, Query, Source
from .hk_financials import TENCENT_SYMBOLS
from .providers import ProviderConfig, ProviderError, make_researcher
from .research_memory import SEARCH_TOPICS as MEMORY_TOPICS

COLLECTOR_VERSION = "issuer-verified-v6"
MAX_SOURCES = 16
MIN_DOCUMENTS = 5
MIN_PUBLISHERS = 3
MIN_OFFICIAL = 2
MIN_SOURCE_CHARS = 180

OFFICIAL_DOMAINS = {
    **dict.fromkeys(TENCENT_SYMBOLS, ("tencent.com",)),
    "AAPL": ("apple.com",),
    "MSFT": ("microsoft.com",),
    "NVDA": ("nvidia.com",),
    "AMZN": ("aboutamazon.com", "amazon.com"),
    "GOOGL": ("abc.xyz", "blog.google", "google.com"),
    "TSLA": ("tesla.com",),
    **dict.fromkeys(("TM", "7203.T", "TOYOF"), ("global.toyota", "toyota.com")),
}
REGULATOR_DOMAINS = ("sec.gov", "hkexnews.hk")
TRANSCRIPT_DOMAINS = ("seekingalpha.com",)
MEDIA_DOMAINS = ("reuters.com", "cnbc.com", "bloomberg.com")
INDUSTRY_DOMAINS = ("gartner.com", "idc.com", "counterpointresearch.com")
PEER_DOMAINS = {
    "AAPL": ("microsoft.com", "google.com", "samsung.com"),
    "MSFT": ("amazon.com", "google.com", "oracle.com"),
    "NVDA": ("amd.com", "intel.com", "broadcom.com"),
    "AMZN": ("microsoft.com", "google.com", "walmart.com"),
    "GOOGL": ("microsoft.com", "meta.com", "amazon.com"),
    "TSLA": ("ford.com", "gm.com", "bydglobal.com"),
}
SEC_CIKS = {**dict.fromkeys(("TM", "7203.T", "TOYOF"), "1094517"), "AAPL": "320193", "MSFT": "789019", "NVDA": "1045810",
            "AMZN": "1018724", "GOOGL": "1652044", "TSLA": "1318605"}

SEARCH_TOPICS = (
    ("performance", "latest quarterly revenue profit earnings financial results"),
    ("segments", "business segment performance product demand geographic revenue"),
    ("outlook", "management guidance outlook forecast earnings call"),
    ("risks", "material risks regulation litigation supply chain competition"),
    ("capital", "cash flow capital expenditure buyback dividend debt"),
    ("filings", "annual report quarterly report 10-K 10-Q results PDF"),
    ("competition", "industry trend market share competitors comparison"),
)
TOPIC_LABELS = {"filings": "公司与监管财报", "risks": "独立媒体风险报道",
                "capital": "现金流与资本配置", "competition": "行业及同行对比",
                "performance": "经营业绩", "segments": "业务分部", "outlook": "管理层展望"}


def coverage_gaps(sources, query):
    """Use dated, readable documents to decide the second search round."""
    begin = query.as_of - timedelta(days=query.window_days - 1)
    current = [s for s in sources if s.published_at and begin <= s.published_at <= query.as_of]
    quality = source_quality(sources, query.as_of)
    gaps = []
    if not quality["met"] or sum(s.source_tier == 1 for s in current) < MIN_OFFICIAL:
        gaps.append("filings")
    if not any(s.source_kind == "media" and "risks" in s.topics for s in current):
        gaps.append("risks")
    cash_terms = re.compile(r"cash flows? from operat|cash .*provided by .*operat|operating cash flows?|"
                            r"经营活动.{0,16}现金流", re.I)
    if not any(s.source_kind in {"official", "regulator"} and cash_terms.search(s.text) for s in current):
        gaps.append("capital")
    if not any(s.source_kind == "industry" for s in current):
        gaps.append("competition")
    return gaps


def _host_matches(host: str, domain: str) -> bool:
    domain = domain.lower().strip().rstrip(".")
    return bool(domain) and (host == domain or host.endswith("." + domain))


def allowed_url(url: str, domains) -> bool:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        return (parts.scheme == "https" and not parts.username and not parts.password
                and parts.port in (None, 443) and any(_host_matches(host, domain) for domain in domains))
    except ValueError:
        return False


def canonical_url(url):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    path = parts.path or "/"
    if _host_matches(host, "cnbc.com") and path.startswith("/amp/"):
        path = path[4:]
    query = parts.query if _host_matches(host, "sec.gov") and parts.path.lower().startswith("/ixviewer/") else ""
    if _host_matches(host, "idc.com") and path.lower().endswith("/getdoc.jsp"):
        query = urlencode([(key, value) for key, value in parse_qsl(parts.query)
                           if key.lower() in {"containerid", "docid"}])
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def relevant_source_url(company: str, url: str) -> bool:
    """Reject known unrelated properties while retaining filings, releases and PDFs."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        path = (parts.path or "/").lower()
    except ValueError:
        return False
    if _host_matches(host, "sec.gov"):
        if not (path.startswith("/archives/edgar/") or path.startswith("/ixviewer/")):
            return False
        cik = SEC_CIKS.get(company)
        if cik and path.startswith("/archives/edgar/data/"):
            return f"/archives/edgar/data/{cik}/" in path
        return True
    if company != "AAPL":
        return True
    if host in {"apple.com", "www.apple.com"}:
        return path.startswith("/newsroom/")
    if host == "investor.apple.com":
        return True
    return not host.endswith("apple.com")


def _hkex_url(url):
    return _host_matches((urlsplit(url).hostname or "").lower().rstrip("."), "hkexnews.hk")


def issuer_matches(company, url, text):
    """Require stock-code or cover-page issuer proof for HKEX documents."""
    if not _hkex_url(url):
        return True
    ticker = re.fullmatch(r"(\d{1,5})\.HK", company)
    codes = {700, 80700} if company in TENCENT_SYMBOLS else ({int(ticker[1])} if ticker else set())
    if not codes:
        return False
    cover = unicodedata.normalize("NFKC", text[:2800])
    explicit = re.search(r"^\s*[(*#]*\s*(?:stock\s+codes?\b|股份代[號号]|股票代[碼码])\s*[:\s(]*"
                         r"(\d{1,5})(?!\d)", cover, flags=re.I | re.M)
    if explicit:
        return int(explicit[1]) in codes
    # Issuer names on a standalone cover line are useful for annual reports
    # that place the stock code outside the extracted first page.
    if company in TENCENT_SYMBOLS:
        for line in cover.splitlines()[:18]:
            name = line.strip(" #*\t").casefold()
            if name in {"tencent holdings limited", "騰訊控股有限公司", "腾讯控股有限公司"}:
                return True
    return False


def _hkex_filing_date(url):
    if not _hkex_url(url):
        return None
    match = re.search(r"/listedco/listconews/sehk/(20\d{2})/(\d{2})(\d{2})/\1\2\3\d+\.pdf$",
                      urlsplit(url).path, re.I)
    if match:
        try:
            return date(*map(int, match.groups()))
        except ValueError:
            pass
    return None


def _parse_date(value) -> date | None:
    if not isinstance(value, str):
        return None
    value = re.sub(r"\s+", " ", value).strip()
    iso = re.match(r"^(20\d{2})-(\d{2})-(\d{2})(?:T|$|\s)", value)
    if iso:
        try:
            return date.fromisoformat("-".join(iso.groups()))
        except ValueError:
            return None
    for pattern in ("%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            continue
    try:
        parsed = parsedate_to_datetime(value)
        return parsed.date() if parsed else None
    except (TypeError, ValueError, OverflowError):
        return None


def _one_date(values) -> date | None:
    parsed = {item for value in values if (item := _parse_date(value)) is not None}
    return next(iter(parsed)) if len(parsed) == 1 else None


def _date_count(values) -> int:
    return len({item for value in values if (item := _parse_date(value)) is not None})


def metadata_date(html: str) -> date | None:
    """Read publication metadata, then conservative visible release-date labels."""
    soup = BeautifulSoup(html, "html.parser")
    metadata = []
    for node in soup.find_all("meta"):
        key = str(node.get("property") or node.get("name") or node.get("itemprop") or "").lower()
        if key in {"article:published_time", "datepublished", "date", "pubdate", "publishdate"}:
            metadata.append(node.get("content", ""))

    def walk(value):
        if isinstance(value, dict):
            if "datePublished" in value:
                metadata.append(value["datePublished"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for node in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            walk(json.loads(node.string or node.get_text()))
        except (ValueError, TypeError):
            pass
    if metadata:
        if (published := _one_date(metadata)) is not None:
            return published
        if _date_count(metadata) > 1:
            return None

    time_values = []
    for node in soup.find_all("time"):
        if node.get("datetime"):
            time_values.append(node.get("datetime"))
        if any(key in str(node.get("class", "")).lower() for key in ("publish", "release", "date")):
            time_values.append(node.get_text(" ", strip=True))
    if time_values:
        if (published := _one_date(time_values)) is not None:
            return published
        if _date_count(time_values) > 1:
            return None

    visible = soup.get_text(" ", strip=True)
    matches = []
    month = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    for pattern in (
        rf"\b(?:PRESS|NEWS)\s+RELEASE\s+({month}\s+\d{{1,2}},\s+20\d{{2}})\b",
        rf"\b(?:Published|Posted|Release Date)\s*[:|-]?\s*({month}\s+\d{{1,2}},\s+20\d{{2}})\b",
    ):
        matches.extend(re.findall(pattern, visible, flags=re.I))
    return _one_date(matches)


def _url_month(url: str) -> date | None:
    try:
        match = re.search(r"/(20\d{2})/(0?[1-9]|1[0-2])(?:/|$)", urlsplit(url).path)
        return date(int(match.group(1)), int(match.group(2)), 1) if match else None
    except (TypeError, ValueError):
        return None


def _clearly_future_title(title: str, url: str, as_of: date) -> bool:
    """Reject explicit future years in a result title or final path segment."""
    path_name = urlsplit(url).path.rsplit("/", 1)[-1]
    value = f"{title} {path_name}"
    values = re.findall(r"(?<!\d)(20\d{2})(?!\d)", value)
    values += re.findall(r"(?<!\d)(20\d{2})\d{4}(?!\d)", value)
    return any(int(value) > as_of.year for value in values)


def _all_domains(official_domains, company):
    values = (*official_domains, *REGULATOR_DOMAINS, *TRANSCRIPT_DOMAINS, *MEDIA_DOMAINS,
              *INDUSTRY_DOMAINS, *PEER_DOMAINS.get(company, ()))
    return tuple(dict.fromkeys(d.lower().strip().rstrip(".") for d in values if d.strip()))


def classify_source(url, official_domains, company):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    path = (parts.path or "").lower()
    publisher = next((d for d in _all_domains(official_domains, company) if _host_matches(host, d)), host)
    if any(_host_matches(host, d) for d in REGULATOR_DOMAINS):
        return 1, "regulator", publisher
    if any(_host_matches(host, d) for d in official_domains):
        tier = 2 if any(word in path for word in ("newsroom", "press", "speech", "product")) else 1
        return tier, "official", publisher
    if any(_host_matches(host, d) for d in TRANSCRIPT_DOMAINS):
        return (2, "transcript", publisher) if "transcript" in path else (4, "other", publisher)
    if any(_host_matches(host, d) for d in MEDIA_DOMAINS):
        return 3, "media", publisher
    if any(_host_matches(host, d) for d in INDUSTRY_DOMAINS):
        return 4, "industry", publisher
    if any(_host_matches(host, d) for d in PEER_DOMAINS.get(company, ())):
        return 4, "industry", publisher
    return 4, "other", publisher


def company_relevant(title, text, symbol, display_name, kind, topics):
    """Keep target-company evidence, not search-result widgets for other stocks."""
    if kind in {"official", "regulator"}:
        return True  # Official identity is checked separately by URL/domain.
    name = re.sub(r"\b(incorporated|inc|corporation|corp|limited|ltd|plc|class\s+[a-z])\b.*$",
                  "", display_name, flags=re.I).strip(" .,()")
    terms = [symbol, name]
    if symbol == "GOOGL":
        terms.extend(["Google", "GOOG"])

    def mentions(value):
        return any(term and re.search(r"(?<![\w])" + re.escape(term) + r"(?![\w])", value, re.I)
                   for term in terms)

    if kind == "transcript":
        ticker_label = re.search(r"\(([A-Z][A-Z0-9.\-]{0,6})\)\s+(?:Q[1-4]|earnings)", title)
        if ticker_label and ticker_label[1] not in terms:
            return False
    if mentions(title):
        return True
    if kind == "other":
        return False
    if re.search(r"\((?:NASDAQ|NYSE|OTC[A-Z]*):", title, re.I) and "competition" not in topics:
        return False
    return mentions(text[:3000])


def _clean_html(html):
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(["head", "script", "style", "noscript", "svg", "nav", "footer"]):
        node.decompose()
    from .tables import html_table_text
    for table in soup.find_all("table"):
        if table.find_parent("table"):
            continue
        if markdown := html_table_text(table):
            table.replace_with("\n\n" + markdown + "\n\n")
    for item in soup.find_all(["p", "h1", "h2", "h3", "h4"]):
        item.insert_after("\n")
    return _clean_extracted_text(soup.get_text(" ", strip=False))


def _clean_extracted_text(raw):
    """Normalize prose while preserving Markdown/PDF table rows and headings."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pdf_text(content):
    try:
        from pypdf import PdfReader
        from .tables import pdf_table_text
        reader = PdfReader(io.BytesIO(content), strict=False)
        pages = []
        for page in reader.pages[:200]:
            prose = page.extract_text() or ""
            tables = ""
            if re.search(r"RMB.{0,16}millions?", prose, re.I):
                try:
                    tables = pdf_table_text(page.extract_text(extraction_mode="layout") or "")
                except Exception:
                    pass  # Keep the readable text if this page has an unsupported layout.
            pages.append(prose + ("\n\n" + tables if tables else ""))
        return "\n\n".join(pages).strip()
    except Exception:
        return ""


async def _fetch_page(client, url, domains):
    """Second read for missing search content; validates every redirect destination."""
    for _ in range(4):
        if not allowed_url(url, domains):
            return None
        try:
            response = await client.get(url, follow_redirects=False)
        except httpx.HTTPError:
            return None
        if response.is_redirect:
            url = urljoin(url, response.headers.get("location", ""))
            continue
        if response.status_code != 200:
            return None
        content_type = response.headers.get("content-type", "").lower()
        if "pdf" in content_type or urlsplit(url).path.lower().endswith(".pdf"):
            return canonical_url(url), "", _pdf_text(response.content), _hkex_filing_date(url)
        if "html" in content_type or "text" in content_type:
            soup = BeautifulSoup(response.text, "html.parser")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            body = soup.find("article") or soup.find("main") or soup.body
            return (canonical_url(url), title,
                    _clean_html(str(body) if body else response.text), metadata_date(response.text))
        return None
    return None


async def _tavily_search(client, api_key, search_query, domains, start, end):
    response = await client.post("https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {api_key}"}, json={
            "query": search_query, "search_depth": "advanced", "chunks_per_source": 3,
            "max_results": 6, "topic": "general", "start_date": start.isoformat(),
            "end_date": end.isoformat(), "include_published_date": True,
            "filter_by_published_date": False, "include_answer": False,
            "include_raw_content": "markdown", "include_domains": list(domains),
            "include_domains_mode": "restrict", "include_usage": True,
        })
    response.raise_for_status()
    data = response.json()
    return data.get("results", []), data.get("usage", {})


async def find_official_financial_reports(company, as_of):
    """Locate dated issuer filings for the selected company while looking up its market data."""
    from .market import discover_domains

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []
    catalogs = {"global.toyota": "https://global.toyota/en/ir/financial-results/"}
    catalog_docs = []
    try:
        async with asyncio.timeout(24):
            domains = await discover_domains(company)
            if not domains:
                return []
            headers = {"Authorization": f"Bearer {api_key}"}
            topics = ("annual report full-year results", "interim quarterly financial results",
                      f"latest financial summary interim and quarter {as_of.year}")
            async with httpx.AsyncClient(timeout=10) as client:
                index_urls = [catalogs[domain] for domain in domains if domain in catalogs]
                searches = [client.post("https://api.tavily.com/search", headers=headers, json={
                    "query": f'{company["name"]} {topic} official investor relations',
                    "include_raw_content": False, "include_answer": False, "include_domains": list(domains),
                    "max_results": 6, "include_published_date": True, "end_date": str(as_of),
                    "start_date": str(as_of - timedelta(days=1096)),
                }) for topic in topics]
                responses = await asyncio.gather(*searches, *(client.get(url) for url in index_urls),
                                                 return_exceptions=True)
                replies, indexes = responses[:len(topics)], responses[len(topics):]
                for index in indexes:
                    if not isinstance(index, httpx.Response) or not index.is_success:
                        continue
                    for anchor in BeautifulSoup(index.text, "html.parser").find_all("a", href=True):
                        title = anchor.get_text(" ", strip=True)
                        url = urljoin(str(index.url), str(anchor["href"]))
                        if "financial summary" in title.casefold() and allowed_url(url, domains):
                            catalog_docs.append({"url": url, "title": title, "filed": None})
    except (ValueError, TypeError, KeyError, ProviderError, httpx.HTTPError, TimeoutError):
        return []
    reports = {}
    keywords = re.compile(r"annual.report|quarter|interim|semi.annual|financial.(?:results|report|statements)|earnings"
                          r"|财务报告|財務報告|年度报告|年度報告|季报|季報|决算|決算", re.I)
    for reply in replies:
        if isinstance(reply, BaseException) or not reply.is_success:
            continue
        try:
            candidates = reply.json().get("results", [])
        except (ValueError, AttributeError):
            continue
        for row in candidates:
            if not isinstance(row, dict):
                continue
            url, title = str(row.get("url") or ""), str(row.get("title") or "")
            if not title or not allowed_url(url, domains) or not keywords.search(title + " " + url):
                continue
            published = _parse_date(row.get("published_date"))
            if _clearly_future_title(title, url, as_of) or (published and not as_of - timedelta(days=1096) <= published <= as_of):
                continue
            url = canonical_url(url)
            reports.setdefault(url, {"title": title, "url": url, "filed": str(published) if published else None})
    return list({row["url"]: row for row in [
        *catalog_docs, *sorted(reports.values(), key=lambda row: row["filed"] or "", reverse=True)
    ]}.values())[:14]


async def _tavily_extract(client, api_key, urls, focus):
    if not urls:
        return {}, []
    response = await client.post("https://api.tavily.com/extract",
        headers={"Authorization": f"Bearer {api_key}"}, json={
            "urls": urls[:20], "query": focus, "chunks_per_source": 5,
            "extract_depth": "advanced", "include_published_date": True,
            "format": "markdown", "timeout": 45, "include_usage": True,
        })
    response.raise_for_status()
    data = response.json()
    return {canonical_url(row["url"]): row for row in data.get("results", [])}, data.get("failed_results", [])


def source_quality(sources, as_of):
    usable = [source for source in sources if source.published_at is not None and source.published_at <= as_of]
    publishers = {source.publisher for source in usable if source.publisher}
    official = [source for source in usable if source.source_kind in {"official", "regulator"}]
    return {"documents": len(usable), "publishers": len(publishers), "official": len(official),
            "undated": sum(source.published_at is None for source in sources),
            "met": len(usable) >= MIN_DOCUMENTS and len(publishers) >= MIN_PUBLISHERS
                   and len(official) >= MIN_OFFICIAL}


async def _legacy_research_rows(query, config, domains, display_name, calls, events, factory):
    """Compatibility path for upstream extensions and isolated integration tests."""
    start = query.as_of - timedelta(days=query.window_days - 1)

    def observer(event, **fields):
        row = {"event": event}
        for key in ("count", "result_count", "content_length", "success", "status"):
            if key in fields:
                row[key] = fields[key]
        events.append(row)

    prompt = (f"Find original financial releases for {display_name} ({query.company}) from {start} "
              f"through {query.as_of}. Focus: {query.focus}. Domains: {', '.join(domains)}.")
    researcher = make_researcher(config, prompt, calls, stage="collection", domains=list(domains),
                                 observer=observer, factory=factory)
    await researcher.conduct_research()
    return [{**row, "topics": ["general"]} for row in researcher.get_research_sources()
            if isinstance(row, dict)]


async def collect_sources(query: Query, *, audit_path=None, config=None, allowed_domains=None,
                          company_name=None, researcher_factory=None, transport=None, timeout=300,
                          progress=None, priority_topic=None) -> list[Source]:
    """Collect a diverse pool and continue searching while quality gates are missed."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("Set TAVILY_API_KEY for web collection, or import a saved source dataset")
    official = allowed_domains or OFFICIAL_DOMAINS.get(query.company)
    if not official:
        raise ValueError("Custom companies require at least one official source domain")
    official = tuple(dict.fromkeys(d.lower().strip().rstrip(".") for d in official if d.strip()))
    domains = _all_domains(official, query.company)
    display_name = company_name or COMPANIES.get(query.company, query.company)
    start = query.as_of - timedelta(days=query.window_days - 1)
    calls, events, rejected, usage = [], [], [], []

    def notify(event, message, **details):
        events.append({"event": event, **details})
        if progress:
            try:
                progress({"event": event, "message": message, **details})
            except Exception:
                pass

    async def process_rows(rows, client, current, limit=MAX_SOURCES):
        by_url = {}
        for row in rows:
            url = row.get("url", "")
            if not isinstance(url, str) or not allowed_url(url, domains):
                continue
            url = canonical_url(url)
            if not relevant_source_url(query.company, url):
                rejected.append({"url": url, "reason": "unrelated_official_path"})
                continue
            stored = by_url.setdefault(url, dict(row))
            stored["topics"] = sorted(set(stored.get("topics", [])) | set(row.get("topics", [])))
            if len(str(row.get("raw_content") or "")) > len(str(stored.get("raw_content") or "")):
                stored["raw_content"] = row["raw_content"]

        needs_extract = [url for url, row in by_url.items()
                         if len(str(row.get("raw_content") or "")) < MIN_SOURCE_CHARS
                         or urlsplit(url).path.lower().endswith(".pdf")]
        try:
            extracted, failed_extracts = await _tavily_extract(client, api_key, needs_extract, query.focus)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError):
            extracted = {}
            failed_extracts = [{"url": url} for url in needs_extract]

        known_urls = {source.url: source for source in current}
        known_hashes = {source.content_hash for source in current}
        financial_pdf_reads = 0
        for url, row in by_url.items():
            if url in known_urls:
                source = known_urls[url]
                source.topics = sorted(set(source.topics) | set(row.get("topics", [])))
                continue
            if len(current) >= limit:
                continue
            if (url_month := _url_month(url)) is not None and url_month > query.as_of.replace(day=1):
                rejected.append({"url": url, "reason": "future_url_month"})
                continue
            if _clearly_future_title(str(row.get("title") or ""), url, query.as_of):
                rejected.append({"url": url, "reason": "future_title_or_filename"})
                continue
            extracted_row = extracted.get(url, {})
            raw = extracted_row.get("raw_content") or row.get("raw_content")
            raw = raw if isinstance(raw, str) else ""
            text = _clean_html(raw) if re.search(r"<table\b", raw, re.I) else _clean_extracted_text(raw)
            page_published = (metadata_date(raw) if raw else None) or _hkex_filing_date(url)
            original_title = ""
            estimated = _parse_date(extracted_row.get("published_date") or row.get("published_date"))
            tier, kind, publisher = classify_source(url, official, query.company)
            identity_unconfirmed = not issuer_matches(query.company, url, text)
            complete_statement = (kind in {"official", "regulator"} and financial_pdf_reads < 3
                                  and urlsplit(url).path.lower().endswith(".pdf") and "\n|" not in text
                                  and re.search(r"results|annual report|quarter|financial statements|業績|业绩",
                                                url + " " + str(row.get("title") or ""), re.I))
            if (len(text) < MIN_SOURCE_CHARS or identity_unconfirmed or complete_statement
                    or page_published is None and estimated is None):
                page = await _fetch_page(client, url, domains)
                financial_pdf_reads += int(bool(complete_statement))
                if page is not None:
                    final_url, page_title, downloaded, fallback_date = page
                    if len(downloaded) >= MIN_SOURCE_CHARS and relevant_source_url(query.company, final_url):
                        if final_url in known_urls:
                            source = known_urls[final_url]
                            source.topics = sorted(set(source.topics) | set(row.get("topics", [])))
                            continue
                        if final_url != url:
                            estimated = None
                        url, original_title = final_url, page_title
                        text = _clean_extracted_text(downloaded)
                        page_published = fallback_date
                        tier, kind, publisher = classify_source(url, official, query.company)
            if not issuer_matches(query.company, url, text):
                rejected.append({"url": url, "reason": "hkex_issuer_unconfirmed_or_mismatched"})
                continue
            if len(text) < MIN_SOURCE_CHARS:
                rejected.append({"url": url, "reason": "no_original_text"})
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in known_hashes:
                continue
            published = page_published or estimated
            date_status = "verified" if page_published else ("estimated" if estimated else "unknown")
            if published is not None and published > query.as_of:
                rejected.append({"url": url, "reason": "future_publication_date",
                                 "published_at": published.isoformat()})
                continue
            title = str(original_title or row.get("title") or extracted_row.get("title") or url)
            if not company_relevant(title, text, query.company, display_name, kind, row.get("topics", [])):
                rejected.append({"url": url, "reason": "unrelated_company_material"})
                continue
            source = Source(id="", company=query.company, url=url,
                title=title, text=text,
                published_at=published, date_status=date_status, source_tier=tier,
                source_kind=kind, publisher=publisher, topics=row.get("topics", []),
                retrieved_at=datetime.now(timezone.utc), content_hash=digest)
            current.append(source)
            known_urls[url] = source
            known_hashes.add(digest)
            notify("source_accepted", f"已接收 T{tier} 来源：{source.title}", title=source.title,
                   source_count=len(current), source_tier=tier, source_kind=kind,
                   published_at=published.isoformat() if published else None, date_status=date_status)
        rejected.extend({"url": row.get("url"), "reason": "advanced_extract_failed"}
                        for row in failed_extracts)

    result, error = [], None
    try:
        notify("collect_start", "正在启动多主题、分层资料搜索", company=query.company,
               official_domains=list(official), search_domains=len(domains))
        async with (
            asyncio.timeout(timeout),
            httpx.AsyncClient(timeout=httpx.Timeout(60), transport=transport,
                              headers={"User-Agent": "FinNewsCourseProject/0.2"}) as client,
        ):
            if researcher_factory:
                config = config or ProviderConfig.from_env()
                rows = await _legacy_research_rows(query, config, domains, display_name,
                                                   calls, events, researcher_factory)
                await process_rows(rows, client, result)
            else:
                deep = query.report_depth == "deep"
                initial = ("performance", "segments", "outlook", "risks" if deep else "filings")
                priority = priority_topic if deep and priority_topic in MEMORY_TOPICS else None
                if priority:
                    initial = (priority, *(topic for topic in initial if topic != priority))
                topics = dict(SEARCH_TOPICS)
                wave = initial
                for wave_index in range(2):
                    notify("search_plan", "正在搜索 " + "、".join(TOPIC_LABELS[t] for t in wave),
                           wave=wave_index + 1, topics=list(wave))
                    tasks = []
                    for topic in wave:
                        topic_query = topics[topic]
                        if wave_index and topic == "risks":
                            topic_query = "independent reporting material risks supplier regulation competition"
                        targeted_domains = {
                            "performance": (*official, *REGULATOR_DOMAINS),
                            "segments": (*official, *REGULATOR_DOMAINS),
                            "outlook": (*official, *TRANSCRIPT_DOMAINS),
                            "filings": (*official, *REGULATOR_DOMAINS),
                            "risks": MEDIA_DOMAINS,
                            "capital": (*official, *REGULATOR_DOMAINS),
                            "competition": (*INDUSTRY_DOMAINS, *MEDIA_DOMAINS, *PEER_DOMAINS.get(query.company, ())),
                        }[topic]
                        if topic == "competition" and deep:
                            if query.company == "AAPL":
                                topic_query = "Gartner worldwide PC shipments quarterly Apple Lenovo HP market share"
                            search_query = f"{topic_query} published {start:%B %Y} to {query.as_of:%B %Y} {display_name}"
                            targeted_domains = INDUSTRY_DOMAINS
                        else:
                            search_query = f"{display_name} {query.company} {topic_query}. Focus: {query.focus}"
                        tasks.append(_tavily_search(client, api_key, search_query, targeted_domains, start, query.as_of))
                    responses = await asyncio.gather(*tasks, return_exceptions=True)
                    topic_batches = []
                    for topic, response in zip(wave, responses, strict=True):
                        if isinstance(response, Exception):
                            code = response.response.status_code if isinstance(response, httpx.HTTPStatusError) else None
                            rejected.append({"topic": topic, "reason": type(response).__name__, "http_status": code})
                            continue
                        topic_rows, topic_usage = response
                        usage.append({"topic": topic, **topic_usage})
                        topic_batches.append([{**row, "topics": [topic]} for row in topic_rows if isinstance(row, dict)])
                    # Interleave themes so the first query cannot fill the entire pool.
                    rows = [batch[i] for i in range(max(map(len, topic_batches), default=0))
                            for batch in topic_batches if i < len(batch)]
                    notify("collect_results", f"本轮找到 {len(rows)} 个候选结果，正在读取原文",
                           candidate_count=len(rows))
                    await process_rows(rows, client, result, limit=8 if wave_index == 0 else MAX_SOURCES)
                    quality = source_quality(result, query.as_of)
                    gaps = coverage_gaps(result, query)
                    notify("quality_gate", "资料门槛检查完成", gaps=gaps, **quality)
                    if wave_index == 0:
                        wave = ([topic for topic in gaps if topic != priority or topic == "risks"]
                                if deep else ("risks", "capital", "competition"))
                        if not wave:
                            break
                        labels = "、".join(TOPIC_LABELS[t] for t in wave)
                        notify("search_expand", f"补搜资料缺口：{labels}" if deep else f"继续检索：{labels}",
                               topics=list(wave), **quality)

        for source in result:
            source.id = "src-" + source.snapshot_hash[:20]
        result.sort(key=lambda source: (source.published_at is None, source.source_tier,
                                        -(source.published_at.toordinal() if source.published_at else 0)))
        quality = source_quality(result, query.as_of)
        if not result:
            codes = {row.get("http_status") for row in rejected}
            if codes & {401, 403}:
                raise ProviderError("搜索服务拒绝访问，请检查 Tavily 密钥权限或账户状态。")
            if codes & {429, 432, 433}:
                raise ProviderError("搜索服务额度或请求频率受限，请稍后重试或检查 Tavily 额度。")
            raise ProviderError("未取得可读取的原文。可换一个研究截止日，或选择标准简报重试；本次采集原因已保存在本地。")
        notify("collect_finish", f"资料采集完成：{len(result)} 篇原文、{quality['publishers']} 个发布方",
               source_count=len(result), **quality)
        return result[:MAX_SOURCES]
    except TimeoutError:
        error = "TIMEOUT"
        raise ProviderError("资料采集超时，请稍后重试。", code=error, retryable=True) from None
    except Exception as exc:
        error = type(exc).__name__
        if isinstance(exc, (ProviderError, ValueError)):
            raise
        raise ProviderError(f"Collection failed ({error}); check search credentials and source availability") from None
    finally:
        if audit_path:
            path = Path(audit_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"query_id": query.id, "collector": COLLECTOR_VERSION,
                "calls": calls, "events": events, "source_count": len(result),
                "source_quality": source_quality(result, query.as_of), "error": error,
                "rejected_sources": rejected, "search_usage": usage,
                "note": "Unknown dates are retained for review but excluded from dated evidence retrieval. "
                        "Search snippets are never evidence; raw or second-read original text is required."},
                indent=2, ensure_ascii=False), encoding="utf-8")
