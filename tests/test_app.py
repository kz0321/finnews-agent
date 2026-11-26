from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_demo_renders_and_generates(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.button(key="generate").click().run()
    assert not app.exception
    assert app.session_state["result"][0].status == "completed"
    assert any("流程完成" in str(metric.value) for metric in app.metric)
    app.radio(key="workspace_nav").set_value("历史记录").run()
    assert not app.exception
    app.button(key="open_history").click().run()
    assert not app.exception
    assert app.session_state["result"][0].source_snapshots
    app.radio(key="workspace_nav").set_value("使用指南").run()
    assert not app.exception


def test_real_mode_explains_missing_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("联网研究").run()
    assert not app.exception
    assert app.button(key="generate").disabled
    assert any("LLM_API_KEY" in str(w.value) for w in app.warning)


def test_report_exploration_and_chat_are_isolated_by_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FINNEWS_DATA_DIR", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    app.button(key="generate").click().run()
    assert not app.exception
    record = app.session_state["result"][0]
    fid = record.brief.findings[1].id
    cid = record.brief.findings[1].evidence_ids[0]
    app.button(key=f"report_cite_{record.id}_{fid}_{cid}").click().run()
    assert not app.exception
    assert app.session_state[f"reader_chunk_{record.id}_brief"] == cid
    assert app.session_state[f"reader_focus_{record.id}_brief"]["quotation"]
    assert any(tab.label == "事件时间线" for tab in app.tabs)
    chunk = next(c for c in app.session_state["result"][1] if c.id == cid)
    app.button(key=f"timeline_open_{record.id}_{chunk.source_id}").click().run()
    assert not app.exception
    focused_cid = app.session_state[f"reader_chunk_{record.id}_timeline"]
    assert next(c for c in app.session_state["result"][1] if c.id == focused_cid).source_id == chunk.source_id
    app.button(key=f"ask_{record.id}_2").click().run()
    assert not app.exception
    history = app.session_state[f"followups_{record.id}"]
    assert len(history) == 1 and history[0]["status"] == "evidence_only"
    answer = history[0]["findings"][0]
    app.button(key=f"answer_cite_{record.id}_0_{answer['id']}_{answer['evidence_ids'][0]}").click().run()
    assert not app.exception
    assert app.session_state[f"reader_chunk_{record.id}_followup"] == answer["evidence_ids"][0]
    app.chat_input[0].set_value("火星上的气温是多少？").run()
    assert not app.exception
    assert app.session_state[f"followups_{record.id}"][-1]["status"] == "insufficient_evidence"
    app.button(key="generate").click().run()
    new_record = app.session_state["result"][0]
    assert new_record.id != record.id
    assert app.session_state[f"followups_{new_record.id}"] == []
    assert len(app.session_state[f"followups_{record.id}"]) == 2
