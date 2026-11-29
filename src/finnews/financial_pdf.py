"""Extract explicitly dated Japanese IFRS financial-summary tables."""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta
from io import BytesIO
from urllib.parse import urlsplit

import httpx
from pypdf import PdfReader

DATE = r"[A-Z][a-z]+ \d{1,2}, 20\d{2}"
FISCAL_PERIOD = re.compile(rf"\(({DATE})\s+(?:through|to)\s+({DATE})\)")
SUMMARY_COLUMNS = ("Sales revenues", "Operating income", "Income before", "Net income")
NUM = re.compile(r"-?\d[\d,]*")


def _day(value):
    return datetime.strptime(value, "%B %d, %Y").date()


def _amount(value):
    token = value.strip().replace(",", "").replace("−", "-")
    if token.startswith("(") and token.endswith(")"):
        token = "-" + token[1:-1]
    return int(token) * 1_000_000


def parse_financial_summary(pages, as_of, url):
    if not any("IFRS" in text for text in pages[:3]):
        return None
    for page in pages[:3]:
        if not all(label in page for label in SUMMARY_COLUMNS):
            continue
        period = FISCAL_PERIOD.search(page) or FISCAL_PERIOD.search(pages[0])
        released = re.search(rf"^\s*({DATE})\s*$", page, re.M)
        heading = re.search(r"^\s*(?:\(1\)\s*)?Consolidated financial results.*$", page, re.M | re.I)
        if not (period and released and heading):
            continue
        start, end = map(_day, period.groups())
        filed = _day(released[1])
        months = round(((end - start).days + 1) / 30.44)
        if not start < end <= filed <= as_of or filed < as_of - timedelta(days=1096) or months not in (3, 6, 9, 12):
            return None
        lines = page[heading.end():].splitlines()
        unit = next((i for i, line in enumerate(lines[:20]) if line.count("Million yen") >= 4), None)
        if unit is None:
            continue
        headers = " ".join(lines[:unit])
        if not all(label in headers for label in SUMMARY_COLUMNS):
            continue
        figures = next((re.split(r"\s{2,}", line.strip()) for line in lines[unit + 1:unit + 5]
                        if re.match(r"\s*FY\s*20\d{2}", line)), [])
        if len(figures) < 8 or not all(NUM.fullmatch(figures[i].replace("−", "-")) for i in (1, 3, 7)):
            continue
        data = {"revenue": _amount(figures[1]), "operating_profit": _amount(figures[3]),
                "net_income": _amount(figures[7]), "start": str(start), "end": str(end), "filed": str(filed),
                "months": months, "currency": "JPY", "basis": "ifrs-full", "url": url}
        for text in pages[3:]:
            if not re.search(r"Consolidated (?:Statement|Statements) of Cash Flows", text, re.I):
                continue
            column = re.search(rf"({DATE})\s{{2,}}({DATE})", text)
            cash = re.search(r"^\s*Net cash provided by \(used in\) operating activities\s{2,}(.+)$", text, re.M)
            if not column or not cash or "Yen in millions" not in text:
                continue
            dates = list(map(_day, column.groups()))
            values = re.findall(r"-?\(?\d[\d,]*\)?", cash[1])
            if end in dates and len(values) == 2:
                data["operating_cash_flow"] = _amount(values[dates.index(end)])
                break
        return data
    return None


async def read_financial_summaries(reports, as_of):
    docs = [report for report in reports if urlsplit(report["url"]).path.lower().endswith(".pdf")
            and re.search(r"financial summary|_summary_|consolidated financial results",
                          report["title"] + " " + report["url"], re.I)]

    async def fetch(client, report):
        try:
            async with client.stream("GET", report["url"]) as response:
                if not response.is_success:
                    return None
                content = bytearray()
                async for block in response.aiter_bytes():
                    content.extend(block)
                    if len(content) > 8_000_000:
                        return None
            if not content.startswith(b"%PDF"):
                return None
            return await asyncio.to_thread(_read_pdf, content, as_of, report["url"])
        except (httpx.HTTPError, ValueError, OSError):
            return None

    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        return [row for row in await asyncio.gather(*(fetch(client, report) for report in docs[:6])) if row]


def _read_pdf(content, as_of, url):
    try:
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text(extraction_mode="layout") for page in reader.pages[:20]]
        return parse_financial_summary(pages, as_of, url)
    except Exception:
        # A damaged or unsupported PDF still appears among the original links.
        return None
