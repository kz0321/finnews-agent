from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest
from finnews import market, peers


def test_streamlit_demo_renders_and_generates(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.radio(key="research_mode").set_value("离线演示").run()
    app.button[0].click().run()
    assert not app.exception
    assert any("completed" in str(metric.value) for metric in app.metric)
    record = app.session_state["result"]["record"]
    finding = record.brief.findings[0]
    cid = finding.evidence_ids[0]
    app.button(key=f"cite-{record.id}-{finding.id}-{cid}").click().run()
    assert not app.exception
    assert app.session_state[f"reader_chunk_{record.id}_brief"] == cid
    app.button(key=f"ask_{record.id}_2").click().run()
    assert not app.exception
    assert app.session_state[f"followups_{record.id}"][0]["status"] == "evidence_only"


    chunk = next(c for c in app.session_state["result"]["chunks"] if c.id == cid)
    app.button(key=f"timeline_open_{record.id}_{chunk.source_id}").click().run()
    focused = app.session_state[f"reader_chunk_{record.id}_timeline"]
    assert next(c for c in app.session_state["result"]["chunks"] if c.id == focused).source_id == chunk.source_id
    app.chat_input[0].set_value("火星上的气温是多少？").run()
    assert app.session_state[f"followups_{record.id}"][-1]["status"] == "insufficient_evidence"
    app.button(key="generate").click().run()
    new_record = app.session_state["result"]["record"]
    assert new_record.id != record.id and new_record.source_snapshots
    assert app.session_state[f"followups_{new_record.id}"] == []
    assert len(app.session_state[f"followups_{record.id}"]) == 2

    app.radio(key="workspace_page").set_value("研究档案").run()
    app.button(key="open_history").click().run()
    assert not app.exception
    assert any("研究档案 · " in heading.value for heading in app.subheader)
    snapshot = tmp_path / "runs" / new_record.id / "sources.json"
    snapshot.unlink()
    app.run()
    assert not app.exception
    assert any("快照" in notice.value for notice in app.error)


def test_tencent_selection_shows_own_financials_with_a_stale_report(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))

    async def market_history(symbol):
        return {"symbol": symbol, "price": None, "rows": [], "source": "https://example.com",
                "currency": "HKD", "as_of": "2026-11-27", "exchange": "Hong Kong"}

    original = peers.fetch_comparison

    async def fetch_comparison(symbol, as_of, **kwargs):
        if symbol == "AAPL":
            return {"rows": [], "disclosures": []}
        return await original(symbol, as_of, **kwargs)

    monkeypatch.setattr(market, "market_history", market_history)
    monkeypatch.setattr(peers, "fetch_comparison", fetch_comparison)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="research_mode").set_value("离线演示").run()
    app.button[0].click().run()
    previous = app.session_state["result"]
    record = previous["record"]
    old_id = record.id
    cutoff = date(2026, 11, 27)
    focus = "earnings, revenue and profitability, business drivers, management outlook, capital allocation and material risks"
    record.query = record.query.model_copy(update={
        "id": f"live-AAPL-{cutoff}-30", "company": "AAPL", "as_of": cutoff, "window_days": 30,
        "focus": focus, "language": "zh-CN", "report_depth": "deep",
    })
    app.session_state["result"] = {**previous, "selection": (
        "联网研究", "B2", record.query.id, "AAPL", cutoff, 30, focus, "zh-CN", "deep",
    )}
    app.session_state["company_candidates"] = [
        {"symbol": "AAPL", "name": "Apple", "exchange": "NASDAQ"},
        {"symbol": "0700.HK", "name": "腾讯控股", "exchange": "Hong Kong"},
    ]
    app.radio(key="research_mode").set_value("联网研究").run()
    app.date_input(key="live_cutoff").set_value(cutoff).run()
    assert any(heading.value == "当前报告 · AAPL" for heading in app.subheader)
    company_picker = next(box for box in app.selectbox if box.label == "确认公司及上市市场")
    company_picker.set_value(1).run()
    assert not app.exception
    assert app.session_state["result"]["record"].id == old_id
    assert not any(heading.value.startswith("当前报告 ·") for heading in app.subheader)
    finance_tabs = [tab.label for tab in app.tabs if tab.label in {"年度及同行对比", "按月看财报"}]
    assert finance_tabs == ["年度及同行对比", "按月看财报"]
    assert any("腾讯控股 · 年度财务全景" in heading.value for heading in app.subheader)
    assert any(metric.label == "经营现金流 · CNY · 百万" and metric.value == "303,052.0" for metric in app.metric)
    assert "Apple" not in app.get("iframe")[0].proto.srcdoc


def test_real_mode_explains_missing_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.button(key="generate").disabled
    assert any("LLM_API_KEY" in str(w.value) for w in app.warning)
