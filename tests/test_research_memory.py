import json
from datetime import date

import httpx

from finnews.collect import collect_sources
from finnews.models import Finding, Query
from finnews.research_memory import recall_search_priority, unresolved_topics
from finnews.store import EvidenceStore


async def test_saved_verification_gap_changes_next_search_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    query = Query(id="apple", company="AAPL", as_of=date(2025, 11, 15),
                  focus="Services and cash flow", report_depth="deep")
    findings = [Finding(id="F1", category="performance", text="Revenue", evidence_ids=["X"]),
                Finding(id="F2", category="capital", text="Operating cash flow", evidence_ids=["X"])]
    gaps = unresolved_topics(findings, {"F1"})
    assert gaps == ["capital"]
    store = EvidenceStore(tmp_path / "evidence.sqlite")
    store.save_run({"id": "prior", "status": "completed", "dataset_kind": "real", "variant": "B2",
                    "query": query.model_dump(mode="json"), "timings": {"unresolved_search_topics": gaps}})
    for updates in ({"as_of": date(2025, 10, 1)}, {"as_of": date(2026, 1, 1)}, {"focus": "Hardware"}):
        assert recall_search_priority(query.model_copy(update=updates), store.list_runs()) is None
    remembered = recall_search_priority(query, store.list_runs())
    assert remembered["run_id"] == "prior"

    calls = []

    def response(request):
        calls.append(json.loads(request.content)["query"])
        return httpx.Response(200, json={"results": [{
            "title": "Apple cash flow", "url": "https://www.apple.com/newsroom/2025/10/results",
            "published_date": "2025-10-30",
            "raw_content": "Apple published results with net cash from operating activities. " * 10,
        }]})

    await collect_sources(query, priority_topic=remembered["topic"], transport=httpx.MockTransport(response))
    assert "cash flow capital expenditure" in calls[0]
    assert 4 <= len(calls) <= 8
