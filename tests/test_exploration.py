import asyncio
import json
from datetime import date

import pytest

from finnews.followup import _evidence, answer_question, requested_finding
from finnews.models import Brief, Chunk, Finding, Query, RunRecord, Source
from finnews.presentation import highlighted_html, publication_timeline, reader_document
from finnews.pipeline import evidence_coverage
from finnews.service import DEMO_DATASET, load_corpus, research


def bundle():
    text = "Intro. Revenue was 100 million USD. A supplier delay could affect deliveries."
    source = Source(id="s1", company="AAPL", url="https://example.test/release", title="Release",
                    text=text, published_at=date(2025, 1, 20))
    start = text.index("Revenue")
    chunk = Chunk(id="c1", source_id="s1", company="AAPL", url=source.url, title=source.title,
                  text=text[start:], start=start, end=len(text), token_count=20, published_at=source.published_at)
    query = Query(id="q1", company="AAPL", as_of=date(2025, 1, 25), source_ids=["s1"])
    brief = Brief(company="AAPL", as_of=query.as_of, window_days=30, findings=[
        Finding(id="F1", text="Revenue was 100 million USD.", evidence_ids=["c1"]),
        Finding(id="F3", text="A supplier delay could affect deliveries.", evidence_ids=["c1"])])
    record = RunRecord(id="a" * 32, query=query, variant="B2", dataset_kind="real", encoder="test",
                       status="completed", brief=brief, selected_ids=["c1"])
    return record, chunk, source


def test_highlight_preserves_text_and_escapes_source_markup():
    text = '<script>alert("test")</script> Revenue was 100 million USD. tail'
    start, end = text.index("Revenue"), text.index(" tail")
    rendered = highlighted_html(text, (start, end), "100 million USD", full=True)
    assert '<script>' not in rendered and '&lt;script&gt;' in rendered
    assert '<mark class="exact-quote">100 million USD</mark>' in rendered
    assert '<mark class="evidence-passage">Revenue was </mark>' in rendered
    assert '<mark class="exact-quote">tail' not in rendered


def test_quote_is_only_highlighted_inside_selected_passage():
    text = "Same quote. Other passage."
    rendered = highlighted_html(text, (12, len(text)), "Same quote.")
    assert 'class="exact-quote"' not in rendered
    with pytest.raises(ValueError):
        highlighted_html(text, (-1, 20))


def test_reader_uses_original_offsets_and_legacy_fallback():
    _, chunk, source = bundle()
    assert reader_document(chunk, [source]) == (source.text, (chunk.start, chunk.end), True)
    assert reader_document(chunk, []) == (chunk.text, (0, len(chunk.text)), False)
    with pytest.raises(ValueError, match="original source"):
        reader_document(chunk.model_copy(update={"text": "Modified"}), [source])


def test_second_finding_means_display_position_not_missing_id():
    record, _, _ = bundle()
    assert requested_finding(record, "第二条结论什么意思？").id == "F3"
    assert requested_finding(record, "解释一下 F1").id == "F1"
    assert requested_finding(record, "第九条") is None


def test_uncited_archived_evidence_is_searchable_and_counted_once():
    record, chunk, _ = bundle()
    peer = chunk.model_copy(update={"source_id": "peer", "id": "c2", "source_tier": 4,
                                    "text": "同行毛利率提升"})
    record.query.source_ids.append("peer")
    pool = [chunk, peer, peer.model_copy(update={"id": "c3"}),
            peer.model_copy(update={"source_id": "outside", "id": "c4"})]
    selected, _ = _evidence(record, pool, "同行毛利率如何？", [])
    assert selected[0].source_id == "peer"
    assert evidence_coverage(record, pool) == [(1, 1, 1), (2, 0, 0), (3, 0, 0), (4, 1, 0)]


@pytest.mark.parametrize("counter,budget", [("bytes", 6000), ("cl100k", 1500)])
def test_followup_selection_preserves_merged_budget_and_small_pool_policy(monkeypatch, counter, budget):
    record, chunk, _ = bundle()
    monkeypatch.setenv("FINNEWS_TOKEN_COUNTER", counter)
    observed = {}
    def select(chunks, as_of, days, **kwargs):
        observed.update(kwargs)
        return list(chunks)
    monkeypatch.setattr("finnews.followup.select_evidence", select)
    _evidence(record, [chunk], "收入是多少？", [])
    assert observed["token_budget"] == budget and observed["max_per_source"] == 8
    record.query.source_ids = ["s1", "s2", "s3"]
    _evidence(record, [chunk], "收入是多少？", [])
    assert observed["max_per_source"] == 3


async def test_offline_questions_extract_evidence_and_abstain(tmp_path):
    _, sources, queries = load_corpus(DEMO_DATASET)
    record, chunks, _ = await research(queries[0], sources, demo=True, dataset_kind="synthetic_demo", output_dir=tmp_path)
    answer = await answer_question(record, chunks, "第二条结论的依据是什么？")
    assert answer.status == "evidence_only" and len(answer.findings) == 1 and not answer.calls
    assert answer.findings[0].text == record.brief.findings[1].text
    mapping = {c.id: c for c in chunks}
    for check in answer.checks:
        assert check.quotation in mapping[check.evidence_ids[0]].text
    risk = await answer_question(record, chunks, "有哪些风险相关的证据？")
    assert risk.findings and any("delay" in f.text for f in risk.findings)
    unknown = await answer_question(record, chunks, "火星上的气温是多少？")
    assert unknown.status == "insufficient_evidence" and not unknown.findings
    missing = await answer_question(record, chunks, "第99条结论是什么？")
    assert not missing.findings and "没有这条" in missing.note


class ScriptedProvider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.prompts = []

    async def generate(self, stage, prompt, evidence_context=""):
        self.calls.append({"stage": stage})
        self.prompts.append((prompt, evidence_context))
        value = next(self.outputs)
        return json.dumps(value)


def verification(quotation="Revenue was 100 million USD."):
    return {"findings": [{"finding_id": "A1", "status": "supported", "evidence_ids": ["c1"],
                           "quotation": quotation}], "retrieval_queries": []}


async def test_real_answer_is_verified_and_leaves_original_report_unchanged():
    record, chunk, _ = bundle()
    before = record.model_dump_json()
    provider = ScriptedProvider([{"findings": [{"id": "A1", "text": "Revenue was 100 million USD.",
                                               "evidence_ids": ["c1"]}]}, verification()])
    answer = await answer_question(record, [chunk], "收入是多少？", provider=provider,
                                   history=[{"question": "第一条讲了什么？", "secret_gold": "DO_NOT_INCLUDE"}])
    assert answer.status == "answered" and len(answer.findings) == 1
    assert [c["stage"] for c in answer.calls] == ["followup", "followup_verify"]
    assert answer.checks[0].quotation in chunk.text
    assert "DO_NOT_INCLUDE" not in provider.prompts[0][0]
    assert record.model_dump_json() == before


@pytest.mark.parametrize("draft", [
    {"findings": [{"id": "A1", "text": "Invented", "evidence_ids": ["outside"]}]},
    {"findings": [{"id": "A1", "text": "Revenue was 100 million USD.", "evidence_ids": ["c1"]}] * 2},
])
async def test_unknown_or_duplicate_answer_citations_fail_closed(draft):
    record, chunk, _ = bundle()
    answer = await answer_question(record, [chunk], "收入是多少？", provider=ScriptedProvider([draft]))
    assert answer.status == "failed" and not answer.findings and answer.error_code == "INVALID_ANSWER"


async def test_wrong_answer_number_cannot_pass_model_supported_label():
    record, chunk, _ = bundle()
    provider = ScriptedProvider([{"findings": [{"id": "A1", "text": "Revenue was 999 million USD.",
                                               "evidence_ids": ["c1"]}]}, verification()])
    answer = await answer_question(record, [chunk], "收入是多少？", provider=provider)
    assert answer.status == "insufficient_evidence" and not answer.findings


async def test_followup_timeout_never_displays_unverified_draft():
    record, chunk, _ = bundle()
    class SlowVerifier(ScriptedProvider):
        async def generate(self, stage, *args):
            if stage == "followup_verify":
                await asyncio.sleep(5)
            return await super().generate(stage, *args)
    provider = SlowVerifier([{"findings": [{"id": "A1", "text": "Revenue was 100 million USD.",
                                            "evidence_ids": ["c1"]}]}])
    answer = await answer_question(record, [chunk], "收入是多少？", provider=provider, timeout_seconds=.1)
    assert answer.status == "failed" and answer.error_code == "TIMEOUT" and not answer.findings


async def test_followup_rejects_wrong_company_future_and_undated_evidence():
    record, chunk, _ = bundle()
    for updates in [{"company": "MSFT"}, {"published_at": None}, {"published_at": date(2026, 1, 1)},
                    {"source_id": "outside"}]:
        provider = ScriptedProvider([])
        answer = await answer_question(record, [chunk.model_copy(update=updates)], "收入是多少？", provider=provider)
        assert answer.status == "insufficient_evidence" and not provider.calls


async def test_failed_report_and_invalid_questions_do_not_call_model():
    record, chunk, _ = bundle()
    record.status = "failed"
    provider = ScriptedProvider([])
    answer = await answer_question(record, [chunk], "收入是多少？", provider=provider)
    assert not answer.findings and not provider.calls
    for question in ["  ", "a" * 1201]:
        with pytest.raises(ValueError):
            await answer_question(record, [chunk], question, provider=provider)


def test_timeline_filters_cutoff_and_pool_and_orders_publication_dates():
    record, chunk, source = bundle()
    others = [source.model_copy(update={"id": sid, "published_at": day}) for sid, day in [
        ("old", date(2024, 1, 1)), ("future", date(2025, 2, 1)), ("unknown", None),
        ("outside", date(2025, 1, 10))]]
    record.query.source_ids += ["old", "future", "unknown"]
    entries = publication_timeline(record, [chunk], [source] + others)
    assert [e.source_id for e in entries] == ["old", "s1"]
    assert entries[0].background and not entries[1].background
    assert entries[1].finding_ids == ("F1", "F3") and entries[1].chunk_id == "c1"
    assert publication_timeline(record, [chunk], [])[0].source_id == "s1"
