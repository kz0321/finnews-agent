from datetime import date

from finnews.collect import _clean_html
from finnews.models import Brief, Finding, Query, Source, Verification
from finnews.pipeline import deterministic_checks
from finnews.retrieval import HashEncoder, Retriever, build_chunks, render_context
from finnews.tables import pdf_table_text


def test_pdf_rows_preserve_exact_period_scale_and_provenance(tmp_path):
    layout = """CONDENSED CONSOLIDATED STATEMENT OF CASH FLOWS
                       Nine months ended 30 September
                             2025              2024
                       RMB’Million     RMB’Million
Net cash flows generated from operating activities       80,400        72,500
"""
    saved = "Preface.\n\n" + pdf_table_text(layout)
    day = date(2025, 11, 17)
    source = Source(id="original", company="0700.HK", url="https://example.com/report",
                    title="Quarterly filing", text=saved, published_at=day)
    chunks = build_chunks(source)
    retriever = Retriever(chunks, HashEncoder(), tmp_path)
    selected = retriever.retrieve("cash flows generated from operating activities", day, 30, mode="bm25", limit=1)
    [row] = selected
    header = row.table_header
    assert header and "Nine months ended 30 September" in header.text and "RMB’Million" in header.text
    assert saved[row.start:row.end] == row.text
    assert saved[header.start:header.end] == header.text
    assert "table_header" in render_context(selected)

    query = Query(id="test", company=source.company, as_of=day, source_ids=[source.id])
    finding = Finding(id="F1", text="Operating cash flow in 2025 was RMB80,400 million.", evidence_ids=[row.id])
    brief = Brief(company=query.company, as_of=day, window_days=30, findings=[finding])
    check = Verification.model_validate({"findings": [{"finding_id": finding.id, "status": "supported",
        "evidence_ids": [row.id], "quotation": row.text}]})
    assert deterministic_checks(brief, check, selected, query)[0].status == "supported"
    finding.text = "Operating cash flow in 2025 was RMB72,500 million."
    assert deterministic_checks(brief, check, selected, query)[0].status == "insufficient_evidence"
    finding.text = "Operating cash flow in 2025 was RMB80,400 billion."
    assert deterministic_checks(brief, check, selected, query)[0].status == "insufficient_evidence"


def test_html_table_retains_caption_and_cells():
    markup = """<table><caption>Consolidated Statements of Operations (USD millions)</caption>
    <tr><th>Item</th><th>2025</th><th>2024</th></tr>
    <tr><td>Revenue</td><td>50</td><td>40</td></tr></table>"""
    text = _clean_html(markup)
    assert "Consolidated Statements of Operations (USD millions)" in text
    assert "| Item | 2025 | 2024 |" in text
    assert "| Revenue | 50 | 40 |" in text


def test_html_grouped_headers_keep_rowspan_and_colspan_column_alignment():
    markup = """<table><caption>Income statement (USD millions)</caption>
    <tr><th rowspan="2">Item</th><th colspan="2">Three Months Ended</th></tr>
    <tr><th>September 2025</th><th>September 2024</th></tr>
    <tr><td>Revenue</td><td>50</td><td>40</td></tr></table>"""
    text = _clean_html(markup)
    assert "| Item | Three Months Ended / September 2025 | Three Months Ended / September 2024 |" in text
    assert "| Revenue | 50 | 40 |" in text
