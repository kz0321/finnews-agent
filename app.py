"""FinNews Agent research workspace. Run with: streamlit run app.py"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import date, datetime
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

import streamlit as st

from finnews.models import Query
from finnews.market import search_companies, discover_domains, market_history
from finnews.dashboard import render_financial_panel, render_market, render_research_views
from finnews.peers import fetch_comparison
from finnews.pipeline import render_brief, report_findings
from finnews.workspace import focus_reference, render_reader, render_followups, render_agent_run
from finnews.service import (DEMO_DATASET, data_dir, load_collection_cache, load_corpus, load_run, parse_corpus,
                             research, save_collection_cache)
from finnews.store import EvidenceStore
from finnews.research_memory import recall_search_priority


st.set_page_config(page_title="FinNews Research Studio", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")
st.html("<style>" + (Path(__file__).parent / ".streamlit" / "theme.css").read_text(encoding="utf-8") + "</style>")
st.markdown("""
<style>
    .block-container { max-width: 1380px; padding-top: 1.6rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 5px 18px rgba(15, 23, 42, .04); }
    div[data-testid="stStatusWidget"] { border-radius: 14px; }
    .fin-hero { background: linear-gradient(120deg,#101014 0%,#21181d 55%,#4c1720 120%);
        color: white; padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;
        box-shadow: 0 14px 36px rgba(15,23,42,.18); }
    .fin-kicker { color:#f5a0a7; font-size:.78rem; font-weight:700; letter-spacing:.12em; }
    .fin-title { font-size:2rem; font-weight:750; margin:.25rem 0; }
    .fin-subtitle { color:#cbd5e1; max-width:850px; line-height:1.65; }
    .original-text { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.7; }
    .evidence-passage, .legend-passage { background: #dbeafe; color: #172554; }
    .exact-quote, .legend-quote { background: #fde68a; color: #422006; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="fin-hero">
  <div class="fin-kicker">EVIDENCE-GROUNDED FINANCIAL RESEARCH</div>
  <div class="fin-title">FinNews Research Studio</div>
  <div class="fin-subtitle">从公司名称开始，连接市场行情、公司披露与研究证据。沿时间线追踪信息，在数字背后找到原文。</div>
</div>
""", unsafe_allow_html=True)

root = data_dir()


@st.cache_resource(show_spinner=False)
def shared_encoder():
    from finnews.retrieval import MiniLMEncoder
    return MiniLMEncoder()


@st.cache_data(ttl=300, show_spinner=False)
def cached_market(symbol):
    return asyncio.run(market_history(symbol))


@st.cache_data(ttl=86400, show_spinner=False)
def cached_domains(company):
    return asyncio.run(discover_domains(company))


@st.cache_data(ttl=21600, show_spinner=False)
def cached_financials(symbol, cutoff, company_name=None):
    return asyncio.run(fetch_comparison(symbol, cutoff, cache_dir=root, company_name=company_name))


def parse_domains(value: str) -> tuple[str, ...]:
    result = []
    for item in value.split(","):
        item = item.strip().lower().removeprefix("https://").removeprefix("http://")
        item = item.split("/", 1)[0].rstrip(".")
        if item and item not in result:
            result.append(item)
    return tuple(result)


def selection_key(mode, variant, query):
    return (mode, variant, query.id, query.company, query.as_of, query.window_days,
            query.focus, query.language, query.report_depth)


def render_result(result, storage_root, *, archived=False):
    record, chunks, saved_sources = result["record"], result["chunks"], result["sources"]
    output = result["output"]
    context = "研究档案" if archived else "当前报告"
    st.subheader(f"{context} · {record.query.company}")
    st.caption(f"研究截止日 {record.query.as_of}")
    if record.timings.get("source_quality", {}).get("met") is False:
        st.warning("有限资料初稿：来源覆盖未达到深度研究门槛，请查看报告中的信息缺口。")
    findings = sum(check.status == "supported" for check in record.checks)
    publishers = len({source.publisher for source in saved_sources if source.publisher})
    metrics = st.columns(6)
    metrics[0].metric("运行状态", record.status)
    metrics[1].metric("通过核验", findings)
    metrics[2].metric("原始来源", len(saved_sources))
    metrics[3].metric("发布方", publishers)
    metrics[4].metric("证据片段", len(record.selected_ids))
    metrics[5].metric("研究耗时", f"{record.timings.get('total_seconds', 0):.1f} 秒")
    if record.error_code:
        message = f"运行状态 {record.error_code} · {record.error_stage or '研究处理'}"
        st.warning(message + (" · 可重试" if record.retryable else ""))
    if record.variant == "B2" and record.status == "completed" and "draft_findings" in record.timings:
        st.caption(f"草稿 {record.timings['draft_findings']} 条，最终 {findings} 条通过核验。")
        if findings == 0:
            st.warning("本次任务已结束，目前没有足够证据支持正文结论。")
    if record.dataset_kind == "real" and not record.financials.get("disclosures"):
        if st.button("补充按月整理的财报", key=f"financial-refresh-{record.id}"):
            cached_financials.clear()
            with st.spinner("正在匹配披露主体并按报告期整理财报…"):
                updated = cached_financials(record.query.company, record.query.as_of, record.financials.get("entity"))
            if updated.get("rows") or updated.get("disclosures") or updated.get("official_reports"):
                record.financials = updated
                target = Path(output)
                (target / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
                (target / "brief.md").write_text(render_brief(record, chunks), encoding="utf-8")
                EvidenceStore(storage_root / "evidence.sqlite").save_run(record.model_dump(mode="json"))
            else:
                st.info(updated.get("message", "当前没有可用的财报数据。"))
    render_research_views(record, saved_sources, chunks)

    brief_tab, evidence_tab, followup_tab, process_tab, export_tab = st.tabs(
        ["研究简报", "证据与核验", "报告追问", "任务轨迹", "导出"])
    with brief_tab:
        markdown = render_brief(record, chunks)
        st.markdown(markdown)
        length = record.timings.get("report_character_count",
            record.timings.get("report_word_count",
                record.timings.get("brief_character_count", record.timings.get("brief_word_count", 0))))
        if not record.timings.get("target_length_met", True):
            st.info(f"新闻分析部分长度为 {length}（不含年度财务底表）。资料较少时系统会优先避免无证据扩写。")
    with evidence_tab:
        evidence_list, reader = st.columns([1, 1.2])
        with evidence_list:
            st.markdown("#### 按结论查看依据")
            by_id = {c.id: c for c in chunks}
            checks = {c.finding_id: c for c in record.checks}
            findings_by_id = {f.id: f for f in report_findings(record)}
            if findings_by_id:
                fid = st.selectbox("选择报告结论", list(findings_by_id), key=f"finding-{record.id}",
                    format_func=lambda value: f"{value} · {findings_by_id[value].text[:65]}")
                finding = findings_by_id[fid]
                st.write(finding.text)
                check = checks.get(fid)
                for cid in dict.fromkeys(finding.evidence_ids):
                    if cid in by_id:
                        chunk = by_id[cid]
                        quote = check.quotation if check and check.status == "supported" and cid in check.evidence_ids else ""
                        st.button(f"查看原文 · {chunk.title}", key=f"cite-{record.id}-{fid}-{cid}",
                            on_click=focus_reference, args=(record.id, cid, quote))
            else:
                st.info("本报告没有可定位的结论。")
        with reader:
            render_reader(record, chunks, saved_sources)
        st.markdown("#### 来源分层与日期状态")
        st.dataframe([{"等级": f"T{source.source_tier}", "类型": source.source_kind,
                       "发布方": source.publisher, "日期": source.published_at,
                       "日期状态": source.date_status, "标题": source.title,
                       "主题": ", ".join(source.topics)} for source in saved_sources],
                     width="stretch", hide_index=True)
        quality = record.timings.get("source_quality", {})
        if quality.get("met") is False:
            st.warning(f"有效文档 {quality['documents']}/5、发布方 {quality['publishers']}/3、"
                       f"官方或监管资料 {quality['official']}/2。")
        if checks:
            st.dataframe([c.model_dump() for c in checks.values()], width="stretch",
                         hide_index=True)
    with followup_tab:
        render_followups(record, chunks, saved_sources)
    with process_tab:
        render_agent_run(record)
        for item in result.get("events", []):
            st.markdown(f"**{item.get('time', '')}**　{item.get('message', item.get('event'))}")
        with st.expander("查看结构化运行记录"):
            st.json({"query": record.query.model_dump(mode="json"), "encoder": record.encoder,
                     "dataset_kind": record.dataset_kind, "timings": record.timings,
                     "trace": record.trace, "calls": record.calls})
    with export_tab:
        markdown = render_brief(record, chunks)
        cols = st.columns(2)
        cols[0].download_button("下载 Markdown 简报", markdown, "finnews-brief.md", "text/markdown",
                                width="stretch")
        cols[1].download_button("下载完整运行记录", record.model_dump_json(indent=2),
                                "finnews-run.json", "application/json", width="stretch")
        st.caption(f"本地输出目录：{Path(output)}")


def render_archive(storage_root: Path):
    database = storage_root / "evidence.sqlite"
    if not database.exists():
        st.info("完成第一份研究后，报告、证据和运行记录会出现在这里。")
        return
    store = EvidenceStore(database)
    rows = store.list_run_summaries(limit=50)
    if not rows:
        st.info("研究档案目前为空。")
        return
    st.dataframe(rows, width="stretch", hide_index=True,
                 column_config={"id": "运行 ID", "created_at": "创建时间", "company": "公司",
                                "as_of": "截止日", "focus": "研究重点", "variant": "配置",
                                "status": "状态", "findings": "结论数", "seconds": "耗时（秒）"})
    labels = {row["id"]: f"{row['company']} · {row['as_of']} · {row['variant']} · {row['status']} · {row['id'][:8]}"
              for row in rows}
    selected = st.selectbox("查看历史报告", list(labels), format_func=labels.get)
    try:
        record, chunks, sources, output = load_run(storage_root, selected)
    except (OSError, ValueError):
        st.error("报告的原始资料快照或引用未通过校验，或本地档案文件缺失。")
        return
    report_path = Path(output) / "brief.md"
    record_path = Path(output) / "run.json"
    if report_path.exists():
        if record_path.exists() and st.button("查看档案详情（含时间线和图表）", key="open_history"):
            st.session_state["archive_details"] = selected
        markdown = report_path.read_text(encoding="utf-8")
        if record_path.exists() and st.session_state.get("archive_details") == selected:
            render_result({"record": record, "chunks": chunks, "sources": sources, "output": output},
                          storage_root, archived=True)
        else:
            st.markdown(markdown)
        cols = st.columns(2)
        cols[0].download_button("下载历史简报", markdown, f"{selected}-brief.md", "text/markdown",
                                width="stretch")
        if record_path.exists():
            cols[1].download_button("下载运行记录", record_path.read_text(encoding="utf-8"),
                                    f"{selected}-run.json", "application/json", width="stretch")
    else:
        st.warning("数据库中保留了这次运行，但对应的简报文件不在当前输出目录。")


with st.sidebar:
    st.markdown("### 研究控制台")
    mode = st.radio("资料模式", ["联网研究", "已导入资料", "离线演示"], index=0, key="research_mode")
    variant = st.selectbox("研究配置", ["B2", "B1", "B0"],
        format_func=lambda v: {"B0": "B0 · 关键词检索", "B1": "B1 · 混合检索",
                               "B2": "B2 · 混合检索 + 事实核验"}[v])
    depth_label = st.selectbox("报告深度", ["深度报告", "标准简报"], index=0)
    language_label = st.selectbox("输出语言", ["中文", "English"], index=0)
    reuse_sources = st.toggle("复用已采集资料", value=True,
                              help="相同公司、日期、窗口和研究重点会跳过重复联网采集，明显缩短运行时间。")
    allow_partial = st.checkbox("资料不足时保留有限资料初稿", value=True,
        help="仍执行事实核验，并显著标明来源覆盖不足；关闭后必须达到深度报告门槛。")
    st.divider()
    deepseek_ready = bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))
    tavily_ready = bool(os.getenv("TAVILY_API_KEY"))
    st.caption(f"{'●' if deepseek_ready else '○'} DeepSeek　 {'●' if tavily_ready else '○'} Tavily")
    st.caption("● 表示本地配置已加载。密钥不会显示在页面或运行记录中。")

page = st.radio("工作区", ["新建研究", "研究档案", "系统状态"], horizontal=True,
                label_visibility="collapsed", key="workspace_page")

sources, query, dataset_kind = [], None, "real"
official_domains: tuple[str, ...] = ()
company_name = None

if page == "新建研究":
    st.subheader("创建研究任务")
    if mode == "离线演示":
        dataset, sources, queries = load_corpus(DEMO_DATASET)
        st.info("离线演示使用虚构资料和确定性逻辑，用于验证软件流程，不调用外部模型。")
        choice = st.selectbox("演示案例", range(len(queries)),
                              format_func=lambda i: f"{queries[i].company} · {queries[i].as_of} · {queries[i].id}")
        query = queries[choice]
        dataset_kind = "synthetic_demo"
    elif mode == "已导入资料":
        st.caption("上传固定原文快照，使用本地 MiniLM 和 DeepSeek 生成可重放的研究结果。")
        uploaded = st.file_uploader("资料快照（JSON）", type="json")
        if uploaded:
            try:
                dataset, sources, queries = parse_corpus(uploaded.getvalue())
                choice = st.selectbox("研究问题", range(len(queries)), format_func=lambda i: queries[i].id)
                query = queries[choice]
                dataset_kind = dataset.get("dataset_kind", "real")
            except (ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
                st.error(f"资料格式不正确：{type(exc).__name__} · {exc}")
    else:
        with st.form("company_search"):
            term = st.text_input("想研究哪家公司？", placeholder="输入中文、英文名称，例如 腾讯、Toyota、Tesla")
            search = st.form_submit_button("搜索公司", type="primary")
        if search:
            st.session_state.pop("company_candidates", None)
            st.session_state.pop("selected_company_symbol", None)
            try:
                with st.spinner("正在查询上市公司目录…"):
                    st.session_state["company_candidates"] = asyncio.run(search_companies(term))
                if not st.session_state["company_candidates"]:
                    st.info("未找到上市公司，请试试完整公司名或英文名称。行情目录不覆盖所有市场。")
            except Exception:
                st.error("公司目录服务暂时不可用，请稍后重试；不会自动猜测股票代码。")
        candidates = st.session_state.get("company_candidates", [])
        company = None
        selected_company = None
        if candidates:
            symbols = [candidate["symbol"] for candidate in candidates]
            chosen = st.selectbox("确认公司及上市市场", range(len(candidates)),
                index=symbols.index(st.session_state["selected_company_symbol"])
                if st.session_state.get("selected_company_symbol") in symbols else 0,
                format_func=lambda i: f"{candidates[i]['name']} · {candidates[i]['symbol']} · {candidates[i]['exchange']}")
            selected_company = candidates[chosen]
            st.session_state["selected_company_symbol"] = selected_company["symbol"]
            company, company_name = selected_company["symbol"], selected_company["name"]
            try:
                render_market(cached_market(company))
            except Exception:
                st.info("该市场行情暂时不可用；公司研究仍可继续。")
        st.caption("公司代码来自上市目录；点击开始后自动发现官网、收集监管与媒体资料，无需手动填写域名。")

        cols = st.columns([1, 1, 2])
        draft = st.session_state.setdefault("live_research_draft", {})
        as_of = cols[0].date_input("研究截止日期", value=draft.get("as_of", date.today()), key="live_cutoff")
        windows = [30, 7]
        days = cols[1].selectbox("回溯窗口", windows, index=windows.index(draft.get("window_days", 30)),
                                 format_func=lambda d: f"最近 {d} 天", key="live_window")
        focus_presets = {
            "综合研究": "earnings, revenue and profitability, business drivers, management outlook, capital allocation and material risks",
            "财报解读": "reported revenue, profitability, segment performance, margins, cash flow and management guidance",
            "风险扫描": "material business, regulatory, legal, supply-chain, technology and macroeconomic risks",
            "战略与产品": "strategy, product launches, investments, partnerships, competitive position and management outlook",
            "自定义": "",
        }
        templates = list(focus_presets)
        focus_choice = cols[2].selectbox("研究模板", templates, index=templates.index(draft.get("template", templates[0])),
                                         key="live_template")
        focus = (st.text_area("自定义研究重点", height=90, value=draft.get("custom_focus", ""),
                              placeholder="说明你希望重点回答的问题", key="live_focus")
                 if focus_choice == "自定义" else focus_presets[focus_choice])
        draft.update(as_of=as_of, window_days=days, template=focus_choice)
        if focus_choice == "自定义":
            draft["custom_focus"] = focus
        language = "zh-CN" if language_label == "中文" else "en"
        report_depth = "deep" if depth_label == "深度报告" else "standard"
        if company:
            try:
                query = Query(id=f"live-{company}-{as_of}-{days}", company=company, as_of=as_of,
                              window_days=days, focus=focus, language=language,
                              report_depth=report_depth)
            except ValueError as exc:
                st.error(f"公司代码或研究设置无效：{exc}")

    missing = []
    if mode != "离线演示" and not deepseek_ready:
        missing.append("LLM_API_KEY（或 OPENAI_API_KEY）")
    if mode == "联网研究" and not tavily_ready:
        missing.append("TAVILY_API_KEY")
    if missing:
        st.warning("请在项目的 .env 中配置 " + "、".join(missing) + "，也可切换到离线演示。")
    live_dependencies_missing = mode != "离线演示" and any(
        find_spec(package) is None for package in ("gpt_researcher", "sentence_transformers")
    )
    if live_dependencies_missing:
        st.warning("真实研究需要联网依赖，请在项目目录执行 uv sync --extra live。")
    start = st.button("开始研究", key="generate", type="primary",
                      disabled=query is None or bool(missing) or live_dependencies_missing,
                      width="stretch")
    if start:
        status = st.status("正在启动研究任务…", expanded=True)
        progress_bar = st.progress(0)
        event_log = []
        stage_values = {"prepare": 5, "encoder": 10, "collect_start": 15, "collect_results": 30,
                        "search_plan": 24, "memory_plan": 12,
                        "source_accepted": 34, "quality_gate": 37, "search_expand": 39,
                        "collect_finish": 42, "chunk": 48, "retrieve": 56,
                        "draft": 68, "verify": 80, "recover": 83, "revise": 88,
                        "recheck": 93, "finish": 97, "saved": 100}

        def update_progress(event):
            current = stage_values.get(event.get("event"), min(95, 13 + len(event_log) * 5))
            value = max(current, event_log[-1]["progress"] if event_log else 0)
            event_log.append({"time": datetime.now().strftime("%H:%M:%S"), **event, "progress": value})
            message = event.get("message", event.get("event", "处理中"))
            status.write(f"`{event_log[-1]['time']}`　{message}")
            progress_bar.progress(value)

        try:
            financial_data = None
            collection_audit = None
            memory_priority = None
            if mode == "联网研究":
                update_progress({"event": "prepare", "message": "正在按披露月份整理截止日前的财报"})
                financial_data = cached_financials(query.company, query.as_of, company_name)
                update_progress({"event": "prepare", "message":
                    f"已整理 {len(financial_data.get('disclosures', []))} 个财报期间，"
                    f"其中年度汇总覆盖 {len(financial_data.get('rows', []))} 个财年"
                    if financial_data.get("rows") or financial_data.get("disclosures")
                    else financial_data.get("message", "暂无可用财务数据")})
                update_progress({"event": "prepare", "message": "正在自动识别公司官网与投资者关系网站"})
                official_domains = tuple(cached_domains(selected_company))
                from finnews.collect import TOPIC_LABELS, collect_sources
                database = root / "evidence.sqlite"
                if variant == "B2" and query.report_depth == "deep" and database.exists():
                    memory_priority = recall_search_priority(query, EvidenceStore(database).list_runs(limit=40))
                priority_topic = memory_priority["topic"] if memory_priority else None
                if priority_topic:
                    update_progress({"event": "memory_plan", "message":
                        f"上一份同主题报告留下资料缺口，首轮优先检索 {TOPIC_LABELS[priority_topic]}"})
                cached = (load_collection_cache(root, query, official_domains, priority_topic=priority_topic)
                          if reuse_sources else None)
                if cached:
                    sources = cached
                    update_progress({"event": "collect_finish",
                                     "message": f"已复用本地资料缓存，共 {len(sources)} 篇原文"})
                else:
                    audit_path = root / "collection-audits" / f"{uuid4().hex}.json"
                    sources = asyncio.run(collect_sources(query,
                        audit_path=audit_path, allowed_domains=official_domains,
                        company_name=company_name, progress=update_progress, priority_topic=priority_topic))
                    collection_audit = {"query_id": query.id, "events": event_log.copy()}
                    save_collection_cache(root, query, sources, official_domains, priority_topic=priority_topic)
                query.source_ids = [s.id for s in sources][:16]
            encoder = None if mode == "离线演示" else shared_encoder()
            record, chunks, output = asyncio.run(research(query, sources, variant=variant,
                demo=mode == "离线演示", dataset_kind=dataset_kind, output_dir=root,
                encoder=encoder, progress=update_progress, allow_partial=allow_partial,
                financial_data=financial_data, collection_audit=collection_audit, memory_priority=memory_priority))
            accepted_ids = set(record.query.source_ids)
            st.session_state["result"] = {"record": record, "chunks": chunks,
                                           "sources": [s for s in sources if s.id in accepted_ids],
                                           "output": str(output), "events": event_log,
                                           "selection": selection_key(mode, variant, query)}
            progress_bar.progress(100)
            status.update(label="研究任务已完成" if record.status == "completed" else "研究未通过完整核验，请查看详情",
                          state="complete" if record.status == "completed" else "error", expanded=False)
        except Exception as exc:
            status.update(label="研究任务未完成", state="error", expanded=True)
            st.error(f"{type(exc).__name__}：{exc}")
            st.caption("运行轨迹已保留在上方，可据此判断是资料不足、外部服务错误还是本地配置问题。")

    result = st.session_state.get("result")
    if result and query and result.get("selection") == selection_key(mode, variant, query):
        render_result(result, root)
    elif query:
        st.info(f"已选择 {company_name or query.company} · {query.company}。点击「开始研究」生成对应报告。")
        if mode == "联网研究":
            with st.spinner("正在加载该公司的财务披露…"):
                preview = cached_financials(query.company, query.as_of, company_name)
            render_financial_panel(preview)


elif page == "研究档案":
    st.subheader("研究档案")
    st.caption("每次运行都会保存简报、原文证据、模型调用记录和核验状态，可随时回看或下载。")
    render_archive(root)

elif page == "系统状态":
    st.subheader("系统状态")
    status_cols = st.columns(4)
    status_cols[0].metric("DeepSeek", "已配置" if deepseek_ready else "未配置")
    status_cols[1].metric("Tavily", "已配置" if tavily_ready else "未配置")
    runs_dir = root / "runs"
    status_cols[2].metric("历史运行", len(list(runs_dir.iterdir())) if runs_dir.exists() else 0)
    cache_dir = root / "collection-cache"
    status_cols[3].metric("资料缓存", len(list(cache_dir.glob("*.json"))) if cache_dir.exists() else 0)
    st.markdown("""
    **速度优化**

    - MiniLM 模型在网页进程内只加载一次。
    - 深度报告先并行收集经营、分部、展望和风险资料，再按覆盖缺口补搜。
    - 相同研究任务可复用分层原文缓存，避免重复联网采集。
    - 文本向量按模型版本和内容哈希持久化，重复检索直接读取本地缓存。

    **资料质量门槛**

    - 深度研究目标为至少 5 篇有效文档、3 个独立发布方、2 篇官方或监管资料。
    - 按资料缺口补搜财报、独立媒体、资本配置和行业比较。
    - PDF 和复杂页面使用高级提取；失败后进行本地二次读取。
    - 日期无法确认的资料会保留为“待确认”，但不会进入有截止日的事实证据。

    **结果记忆**

    - SQLite 保存来源、证据片段、运行和调用记录。
    - 每次研究单独保存简报、原始证据和完整 JSON 记录。
    - “研究档案”可直接回看和下载历史结果。
    """)
