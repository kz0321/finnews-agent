"""Interactive report exploration components for the Streamlit workspace."""
from __future__ import annotations

import asyncio
import json
import os
from datetime import timedelta
from urllib.parse import urlsplit

import streamlit as st

from .followup import answer_question
from .presentation import highlighted_html, publication_timeline, reader_document


def render_agent_run(record):
    from .collect import TOPIC_LABELS

    trace = {row["state"]: row for row in record.trace}
    timing = record.timings
    stats = st.columns(4)
    stats[0].metric("入选证据片段", len(record.selected_ids))
    stats[1].metric("通过核验的结论", sum(check.status == "supported" for check in record.checks))
    stats[2].metric("本地补证轮次", int("recover" in trace))
    stats[3].metric("模型调用", len(record.calls))
    omitted = len(trace.get("invalid_citations", {}).get("finding_ids", []))
    if rejected := timing.get("issuer_rejected_count", 0):
        st.write(f"发行人校验排除了 {rejected} 份港交所资料。")
    if omitted:
        st.write(f"排除了 {omitted} 条引用编号无法定位的草稿结论，继续核验其余结论。")

    for index, topics in enumerate(timing.get("search_plan", []), 1):
        labels = "、".join(TOPIC_LABELS.get(topic, topic) for topic in topics)
        st.write(f"第 {index} 轮搜索 · {labels}")
    if "verify" in trace:
        recovered = trace.get("recovered", {}).get("new_chunk_ids", [])
        if "revise" in trace:
            unresolved = trace.get("finish", {}).get("unresolved_ids", [])
            flagged = len(trace["revise"].get("flagged_ids", []))
            st.write(f"核验标出 {flagged} 条待修订，补入 {len(recovered)} 个原文片段。"
                     f"最终留下 {len(unresolved)} 条未解决的草稿结论。")
        elif trace.get("finish", {}).get("reason") == "all_checks_passed":
            st.write("首轮核验通过，结束任务。")

    remembered = timing.get("memory_priority")
    if remembered:
        label = TOPIC_LABELS.get(remembered["topic"], remembered["topic"])
        st.write(f"读取上次缺口 · {label} · {remembered['as_of']} · 档案 {remembered['run_id'][:8]}")
    gaps = list(dict.fromkeys([*timing.get("source_quality", {}).get("remaining_gaps", []),
                               *timing.get("unresolved_search_topics", [])]))
    if gaps and record.query.report_depth == "deep" and record.variant == "B2" and record.status == "completed":
        st.write("留给下一次同主题研究 · " + "、".join(TOPIC_LABELS.get(topic, topic) for topic in gaps))


def focus_reference(run_id, chunk_id, quotation="", slot="brief"):
    """A callback runs before rerendering so the adjacent reader updates immediately."""
    st.session_state[f"reader_chunk_{run_id}_{slot}"] = chunk_id
    st.session_state[f"reader_focus_{run_id}_{slot}"] = {"chunk_id": chunk_id, "quotation": quotation}


def render_reader(record, chunks, sources, slot="brief"):
    st.markdown("#### 原文阅读器")
    available = {c.id: c for c in chunks if c.source_id in record.query.source_ids
                 and c.company == record.query.company}
    if not available:
        st.info("这份研究没有可展示的原文片段。")
        return
    key = f"reader_chunk_{record.id}_{slot}"
    if st.session_state.get(key) not in available:
        preferred = [cid for cid in record.selected_ids if cid in available]
        st.session_state[key] = preferred[0] if preferred else next(iter(available))
    cid = st.selectbox("选择原文片段", list(available), key=key,
                       format_func=lambda value: f"{available[value].title} · {value[-6:]}")
    chunk = available[cid]
    focus = st.session_state.get(f"reader_focus_{record.id}_{slot}", {})
    quotation = focus.get("quotation", "") if focus.get("chunk_id") == cid else ""
    if focus.get("chunk_id") != cid:
        quotation = next((c.quotation for c in record.checks
                          if c.status == "supported" and cid in c.evidence_ids
                          and c.quotation and c.quotation in chunk.text), "")
    st.write(chunk.title)
    st.caption(f"资料发布日期：{chunk.published_at or '未知'} · 来源：{chunk.source_id}")
    if chunk.published_at is None:
        st.warning("发布日期未知，这份资料未作为窗口内事件证据。")
    elif chunk.published_at > record.query.as_of:
        st.warning("这份资料晚于研究截止日期，未参与报告检索。")
    elif chunk.published_at < record.query.as_of - timedelta(days=record.query.window_days - 1):
        st.caption("这是一份研究窗口之前的历史背景资料。")
    full = st.toggle("查看完整原文", key=f"reader_full_{record.id}_{slot}")
    try:
        text, passage, has_original = reader_document(chunk, sources)
        if chunk.table_header:
            st.caption("原表表头 · 财期和单位")
            st.code(chunk.table_header.text, language=None)
        with st.container(height=510, border=True):
            st.html(highlighted_html(text, passage, quotation, full=full))
        if not has_original:
            st.caption("旧版记录未保存完整原文，目前展示当时保存的片段。")
        st.markdown('<div class="highlight-legend"><span class="legend-passage">蓝色：引用片段</span>'
                    ' <span class="legend-quote">黄色：精确引句</span></div>', unsafe_allow_html=True)
        st.caption(f"原文字符位置：[{chunk.start}, {chunk.end})。点击左侧引用可切换定位。")
        try:
            if urlsplit(chunk.url).scheme in {"http", "https"}:
                st.link_button("打开来源网页", chunk.url)
        except ValueError:
            st.caption("来源网页地址无效。")
    except ValueError:
        st.error("原文快照与片段不一致，无法可靠定位。请重新导入正确的资料。")


def render_timeline(record, chunks, sources):
    st.caption("按资料发布日期排列，发布日期不等于事件发生日期。每个节点代表一份资料，转载不自动视为独立事件。")
    timeline, reader = st.columns([1.15, 1], gap="large")
    with timeline:
        a, b = st.columns(2)
        current_only = a.checkbox("只看窗口内资料", value=True, key=f"timeline_current_{record.id}")
        cited_only = b.checkbox("只看报告引用", key=f"timeline_cited_{record.id}")
        newest_first = st.toggle("最新资料在前", key=f"timeline_reverse_{record.id}")
        entries = publication_timeline(record, chunks, sources)
        shown = [e for e in entries if (not current_only or not e.background) and (not cited_only or e.finding_ids)]
        if newest_first:
            shown.reverse()
        st.caption(f"共 {len(shown)} 份资料 · 点击节点下方按钮定位原文")
        findings = {f.id: f for f in record.brief.findings} if record.brief else {}
        for entry in shown:
            with st.container(border=True):
                st.markdown(f'<div class="timeline-date">{entry.published_at.isoformat()} '
                            f'· {"历史背景" if entry.background else "窗口内资料"}</div>', unsafe_allow_html=True)
                st.write(entry.title)
                for fid in entry.finding_ids:
                    st.caption(f"关联结论 {fid}")
                    st.write(findings[fid].text)
                if not entry.finding_ids:
                    st.caption("资料已保存，尚未被这份简报引用。")
                st.button("在右侧查看原文", key=f"timeline_open_{record.id}_{entry.source_id}",
                    disabled=entry.chunk_id is None, on_click=focus_reference,
                    args=(record.id, entry.chunk_id, "", "timeline"))
        if not shown:
            st.info("当前筛选下没有资料，请调整筛选条件。")
    with reader:
        render_reader(record, chunks, sources, slot="timeline")


def render_followups(record, chunks, sources):
    st.caption("围绕当前报告继续提问。回答仅使用本报告保存的证据，不会联网扩展资料。")
    chat, reader = st.columns([1.15, 1], gap="large")
    with chat:
        key = f"followups_{record.id}"
        messages = st.session_state.setdefault(key, [])
        demo = record.dataset_kind != "real"
        disabled = record.status == "failed" or (not demo and not (
            os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")))
        if demo:
            st.info("离线演示会定位并摘录相关原文，无需密钥；自然语言解释需要在真实资料模式下使用模型。")
        elif disabled and record.status != "failed":
            st.warning("请先在项目 .env 中配置 LLM_API_KEY。追问无需搜索密钥或 MiniLM。")
        if record.status != "completed":
            st.warning("当前报告尚未完整核验。追问不会改变原报告的状态。")
        suggestions = ["这份报告主要讲了什么？", "有哪些风险相关的证据？",
                       "第二条结论的依据是什么？" if record.brief and len(record.brief.findings) >= 2
                       else "第一条结论的依据是什么？"]
        suggested = None
        for col, text in zip(st.columns(3), suggestions):
            if col.button(text, key=f"ask_{record.id}_{suggestions.index(text)}", disabled=disabled or len(messages) >= 20):
                suggested = text
        conversation = st.container()
        question = st.chat_input("例如：第二条结论的依据是什么？", key=f"question_{record.id}", max_chars=1200,
                                 disabled=disabled or len(messages) >= 20)
        asked = question or suggested
        if asked and asked.strip():
            with st.spinner("正在查找并核对本报告中的证据…"):
                answer = asyncio.run(answer_question(record, chunks, asked, history=messages))
                messages.append(answer.model_dump(mode="json"))
        with conversation:
            if not messages:
                st.caption("可以点击上方问题开始，也可以输入自己的问题。每条回答都能回到原文核对。")
            for index, message in enumerate(messages):
                with st.chat_message("user"):
                    st.write(message["question"])
                with st.chat_message("assistant"):
                    if message["status"] == "failed":
                        st.error(message["note"])
                    elif not message["findings"]:
                        st.info(message["note"])
                    else:
                        st.caption(message["note"])
                        checks = {c["finding_id"]: c for c in message["checks"]}
                        for finding in message["findings"]:
                            st.write(finding["text"])
                            check = checks.get(finding["id"], {})
                            for cid in finding["evidence_ids"]:
                                st.button("查看回答依据", key=f"answer_cite_{record.id}_{index}_{finding['id']}_{cid}",
                                    on_click=focus_reference, args=(record.id, cid, check.get("quotation", ""), "followup"))
                    if message["calls"]:
                        with st.expander("本次追问的请求记录"):
                            st.json(message["calls"])
        if len(messages) >= 20:
            st.caption("本报告当前会话已达 20 次追问，可下载后清空继续。")
        if messages:
            st.download_button("下载追问记录", json.dumps({"run_id": record.id, "messages": messages},
                ensure_ascii=False, indent=2), "finnews-followups.json", "application/json", key=f"chat_download_{record.id}")
            if st.button("清空本报告的对话", key=f"clear_chat_{record.id}"):
                st.session_state[key] = []
                st.rerun()
        st.caption("对话仅保留在当前浏览器会话中；切换报告后，各报告的对话分别保存。")
    with reader:
        render_reader(record, chunks, sources, slot="followup")
