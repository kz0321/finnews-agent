import asyncio
import json
from datetime import date, timedelta

import httpx
import pytest

from finnews.collect import _fetch_page, collect_sources
from finnews.models import Brief, Chunk, Finding, Query, Source, Verification
from finnews.pipeline import Pipeline, deterministic_checks
from finnews.providers import HostedProvider, ProviderConfig, ProviderError
from finnews.service import DEMO_DATASET, load_corpus, load_run, research
from finnews.store import EvidenceStore
from finnews.verification import quantity_binding_error


@pytest.mark.parametrize("claim,evidence", [
    ("Revenue was 10 million USD.", "Revenue was 100 million USD. Net income was 10 million USD."),
    ("Revenue was 10 million USD.", "Revenue was 100 million USD and net income was 10 million USD."),
    ("Q1 revenue was 10 million USD.", "Q1 revenue was 100 million USD; Q2 revenue was 10 million USD."),
    ("Q2 revenue was 100 million USD.", "Q1 revenue was 100 million USD and Q2 revenue was 10 million USD."),
    ("Revenue increased 10%.", "Revenue decreased 10%."),
    ("Revenue increased.", "Revenue did not increase."),
    ("Revenue was 109 million USD.", "Revenue was 117 million USD, compared with 109 million USD in the prior month."),
    ("Revenue was 10 million EUR.", "Revenue was 10 million USD. Net income was 10 million EUR."),
    ("Revenue was $2025.", "Revenue was $2024."),
    ("Gross margin increased 1%.", "Gross margin increased 100 bps."),
])
def test_metric_bindings_cannot_borrow_other_values(claim, evidence):
    assert quantity_binding_error(claim, evidence)


@pytest.mark.parametrize("claim,evidence", [
    ("Revenue was 1000 million USD.", "Revenue was 1 billion USD."),
    ("Revenue was $1.0 billion.", "Revenue was $1000 million."),
    ("Gross margin increased 1 percentage point.", "Gross margin increased 100 bps."),
    ("Q1 revenue was 10 million USD.", "Q1 revenue was 10 million USD; Q2 revenue was 20 million USD."),
    ("Q1 revenue was 10 million USD.", "First quarter revenue was 10 million USD."),
])
def test_equivalent_units_and_correct_metric_are_accepted(claim, evidence):
    assert quantity_binding_error(claim, evidence) is None


def test_support_is_bound_to_the_quotation_not_other_chunk_text():
    text = "Revenue was 100 million USD. Net income was 10 million USD."
    chunk = Chunk(id="c", source_id="s", company="AAPL", url="https://example.test", title="Earnings",
                  text=text, start=50, end=50 + len(text), token_count=20, published_at=date(2025, 1, 20))
    query = Query(id="q", company="AAPL", as_of=date(2025, 1, 25), source_ids=["s"])
    brief = Brief(company="AAPL", as_of=query.as_of, window_days=30,
                  findings=[Finding(id="F", text="Revenue was 100 million USD.", evidence_ids=["c"])])
    verification = Verification.model_validate({"findings": [{"finding_id": "F", "status": "supported",
        "evidence_ids": ["c"], "quotation": "Net income was 10 million USD."}]})
    assert deterministic_checks(brief, verification, [chunk], query)[0].status == "insufficient_evidence"
    verification.findings[0].quotation = "Revenue was 100 million USD."
    verification.findings[0].original_spans = [{"start": -99}]
    check = deterministic_checks(brief, verification, [chunk], query)[0]
    assert check.status == "supported"
    assert check.original_spans == [{"chunk_id": "c", "source_id": "s", "start": 50,
                                     "end": 50 + len(verification.findings[0].quotation)}]


@pytest.mark.parametrize("field,value", [("published_at", date(2024, 1, 1)), ("url", "https://other.test"),
                                         ("title", "Changed"), ("company", "MSFT")])
def test_source_metadata_is_immutable(tmp_path, field, value):
    source = Source(id="s", company="AAPL", url="https://example.test", title="Release", text="Revenue 100.",
                    published_at=date(2025, 1, 20))
    store = EvidenceStore(tmp_path / "evidence.sqlite")
    store.upsert_source(source)
    with pytest.raises(ValueError, match="immutable"):
        store.upsert_source(source.model_copy(update={field: value}))
    store.upsert_source(source.model_copy(update={"retrieved_at": source.retrieved_at + timedelta(days=1)}))
    assert store.get_sources()[0] == source


async def test_run_bundle_can_be_restored_and_detects_tampering(tmp_path):
    _, sources, queries = load_corpus(DEMO_DATASET)
    record, chunks, output = await research(queries[0], sources, demo=True, dataset_kind="synthetic_demo", output_dir=tmp_path)
    restored, saved_chunks, originals, _ = load_run(tmp_path, record.id)
    assert restored == record and saved_chunks == chunks
    assert record.source_snapshots == {s.id: s.snapshot_hash for s in originals}
    payload = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    payload[0]["published_at"] = "2000-01-01"
    (output / "sources.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshots"):
        load_run(tmp_path, record.id)


async def test_run_deadline_is_shared_by_all_stages():
    _, sources, queries = load_corpus(DEMO_DATASET)
    from finnews.demo import DemoProvider
    from finnews.retrieval import HashEncoder, build_chunks

    query = queries[0]
    pool = [s for s in sources if s.id in query.source_ids]

    class SlowProvider(DemoProvider):
        async def generate(self, *args, **kwargs):
            await asyncio.sleep(.05 if args[0] == "draft" else 10)
            return await super().generate(*args, **kwargs)

    class Retriever:
        encoder = HashEncoder()
        def retrieve(self, *args, **kwargs):
            return [c for s in pool for c in build_chunks(s)
                    if c.published_at and query.as_of - timedelta(days=query.window_days) < c.published_at <= query.as_of][:2]

    result = await Pipeline(Retriever(), SlowProvider(), timeout_seconds=2, total_timeout_seconds=.4).run(query)
    assert result.status == "unverified" and result.brief
    assert result.error_code == "TIMEOUT" and result.error_stage == "verify" and result.retryable
    assert result.timings["total_seconds"] < 1


async def test_provider_deadline_includes_retry_backoff():
    provider = HostedProvider(ProviderConfig("secret", timeout=.03), transport=httpx.MockTransport(
        lambda request: httpx.Response(429, headers={"retry-after": "5"})))
    with pytest.raises(TimeoutError):
        await provider.generate("verify", "check")
    assert len(provider.calls) == 1


async def test_body_date_and_final_url_come_from_same_response():
    text = "Revenue was 100 million USD. " * 5
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(302, headers={"location": "/release"})
        return httpx.Response(200, headers={"content-type": "text/html"}, text=
            f'<html><head><title>Release</title><meta name="date" content="2025-01-20"></head>'
            f'<body><nav>Ignore navigation</nav><article>{text}</article></body></html>')
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        url, title, body, day = await _fetch_page(client, "https://apple.com/old", ["apple.com"])
    assert url == "https://apple.com/release" and title == "Release"
    assert body == text.strip() and day == date(2025, 1, 20)


async def test_collection_deadline_covers_page_fetch_and_audits_timeout(tmp_path, monkeypatch):
    import finnews.collect as collector
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    class Researcher:
        async def conduct_research(self):
            pass
        def get_research_sources(self):
            return [{"url": "https://apple.com/release", "raw_content": "candidate"}]
    monkeypatch.setattr(collector, "make_researcher", lambda *a, **kw: Researcher())
    async def slow(request):
        await asyncio.sleep(1)
        return httpx.Response(200)
    audit = tmp_path / "audit.json"
    with pytest.raises(ProviderError) as err:
        await collect_sources(Query(id="q", company="AAPL", as_of=date(2025, 1, 25)),
            config=ProviderConfig("secret"), transport=httpx.MockTransport(slow), timeout=.03, audit_path=audit)
    assert err.value.code == "TIMEOUT" and err.value.retryable
    assert json.loads(audit.read_text())["error"] == "TIMEOUT"


def test_translated_disclosure_date_and_wrapped_quote_match_original_span():
    text = "Revenue was 100\nmillion USD. Profit was 20 million USD."
    chunk = Chunk(id="c", source_id="s", company="AAPL", url="https://example.test", title="Release",
                  text=text, start=15, end=15 + len(text), token_count=16, published_at=date(2025, 1, 20))
    query = Query(id="q", company="AAPL", as_of=date(2025, 1, 25), source_ids=["s"], language="zh-CN")
    finding = Finding(id="F", text="Apple 于2025年1月20日披露收入为100 million USD。", evidence_ids=["c"])
    brief = Brief(company="AAPL", as_of=query.as_of, window_days=30, findings=[finding])
    verification = Verification.model_validate({"findings": [{"finding_id": "F", "status": "supported",
        "evidence_ids": ["c"], "quotation": "Revenue was 100 million USD."}]})
    check = deterministic_checks(brief, verification, [chunk], query)[0]
    assert check.status == "supported"
    assert check.quotation == "Revenue was 100\nmillion USD."
    assert check.original_spans[0]["end"] == 15 + len(check.quotation)

    brief.findings[0].text = finding.text.replace("1月20日", "1月21日")
    assert deterministic_checks(brief, verification, [chunk], query)[0].status == "insufficient_evidence"
