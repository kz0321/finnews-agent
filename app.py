"""FinNews research workspace. Run with: streamlit run app.py."""
import asyncio
import hashlib
import importlib.util
import json
import os
import time
import uuid
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st

from finnews.models import COMPANIES, Query
from finnews.pipeline import render_brief
from finnews.service import DEMO_DATASET, data_dir, load_corpus, load_run, research
from finnews.store import EvidenceStore
from finnews.workspace import focus_reference, render_followups, render_reader, render_timeline


st.set_page_config(page_title="FinNews · 金融研究工作台", page_icon="◈", layout="wide")
st.markdown("""
<style>
:root { --ink:#12243e; --muted:#596b82; --teal:#087f83; }
.stApp { background:#f3f6fb; }
.block-container { max-width:1360px; padding-top:2.1rem; padding-bottom:3rem; }
h1,h2,h3 { color:var(--ink); letter-spacing:-.035em; }
p,li { font-size:1rem; }
[data-testid="stSidebar"] { background:#11253e; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#e2ebf6; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#12243e; }
.brand { color:#fff; font-size:1.75rem; font-weight:800; letter-spacing:-.04em; }
.brand small { display:block; color:#9bb5ce; font-size:.875rem; font-weight:400; margin-top:.5rem; letter-spacing:.06em; }
.eyebrow { color:var(--teal); font-size:.875rem; font-weight:700; letter-spacing:.14em; margin-bottom:.6rem; }
.hero-title { font-size:clamp(2rem,3.7vw,3rem); font-weight:800; line-height:1.25; margin:0 0 .8rem; color:var(--ink); }
.hero-copy { color:var(--muted); line-height:1.8; max-width:740px; margin-bottom:1.4rem; }
.pill { display:inline-block; background:#e0f2ee; color:#07666b; border:1px solid #b4ded7;
  border-radius:999px; padding:.35rem .8rem; font-size:.875rem; font-weight:600; margin:.25rem .3rem .25rem 0; }
[data-testid="stMetric"] { background:white; border:1px solid #dbe3ef; border-radius:14px; padding:1.1rem 1.25rem; }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stMetricValue"] { font-size:1.5rem; color:var(--ink); }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius:16px; background:white; }
.step-card { background:#fff; border:1px solid #dbe3ef; border-top:3px solid #087f83; border-radius:12px;
 padding:1.25rem; min-height:150px; margin-top:.25rem; }
.step-card strong { display:block; color:var(--ink); font-size:1.05rem; margin-bottom:.65rem; }
.step-card p { color:var(--muted); font-size:.95rem; margin:0; line-height:1.7; }
.section-label { color:var(--muted); font-size:.875rem; letter-spacing:.06em; margin-top:1.3rem; }
.footer { color:#63748b; border-top:1px solid #dbe3ef; padding-top:1rem; margin-top:2.5rem; font-size:.875rem; }
.original-text { white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.9; color:#12243e; font-size:1rem; }
.evidence-passage { background:#dceef8; color:#12243e; padding:.12em 0; }
.exact-quote { background:#ffe596; color:#422b00; padding:.12em 0; border-bottom:2px solid #cc950c; }
.highlight-legend { font-size:.875rem; margin:.6rem 0; line-height:1.8; }
.legend-passage { background:#dceef8; color:#12243e; padding:.2rem .5rem; border-radius:4px; }
.legend-quote { background:#ffe596; color:#422b00; padding:.2rem .5rem; border-radius:4px; }
.timeline-date { border-left:3px solid #087f83; padding-left:.65rem; color:#087075; font-size:.95rem; font-weight:700; }
button[kind="primary"] { border-radius:9px; font-weight:600; }
@media(max-width:700px) { .block-container { padding-top:1rem; } .step-card { min-height:0; margin-bottom:.5rem; } }
</style>
""", unsafe_allow_html=True)
st.html("<style>" + (Path(__file__).parent / ".streamlit" / "theme.css").read_text(encoding="utf-8") + "</style>")
root = data_dir()
if "workspace_id" not in st.session_state:
    st.session_state.workspace_id = uuid.uuid4().hex

COMPANY_NAMES = {"AAPL": "苹果", "MSFT": "微软", "NVDA": "英伟达", "AMZN": "亚马逊", "GOOGL": "谷歌"}
STATUS = {"completed": "流程完成", "unverified": "未经完整核验", "failed": "运行失败"}
STAGES = {"prepare": "正在整理原文与建立索引", "retrieve": "正在检索相关证据", "draft": "正在撰写研究简报",
          "verify": "正在核对结论与原文", "recover": "正在补充检索证据", "recovered": "补充证据已就绪",
          "revise": "正在修订证据不足的结论", "recheck": "正在复核修订内容", "schema_repair": "正在修复输出格式",
          "finish": "研究流程已完成", "timeout": "时间预算已用尽", "failed": "研究流程未完成"}


def safe_link(label, url):
    if urlsplit(url).scheme in {"http", "https"}:
        st.link_button(label, url)
    else:
        st.caption("来源未提供可打开的网页链接")


def prerequisites(live=False):
    missing = []
    if not (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")):
        missing.append("在项目 .env 中填写 LLM_API_KEY")
    if live and not os.getenv("TAVILY_API_KEY"):
        missing.append("在项目 .env 中填写 TAVILY_API_KEY")
    if any(importlib.util.find_spec(name) is None for name in ("gpt_researcher", "sentence_transformers")):
        missing.append('安装真实研究依赖：python -m pip install -e ".[live]"')
    return missing


def cards(titles, copies):
    for col, title, copy in zip(st.columns(3), titles, copies):
        with col:
            st.markdown(f'<div class="step-card"><strong>{title}</strong><p>{copy}</p></div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown('<div class="brand">◈ FinNews<small>FINANCIAL RESEARCH WORKSPACE</small></div>', unsafe_allow_html=True)
    st.divider()
    st.subheader("资料来源")
    mode = st.radio("资料模式", ["离线演示", "已导入资料", "联网研究"], label_visibility="collapsed")
    st.caption({"离线演示": "无需密钥，用虚构案例体验完整研究流程。", "已导入资料": "在固定原文快照上开展研究。",
                "联网研究": "搜索官方公告，采集原文后进行研究。"}[mode])
    st.divider()
    with st.expander("研究策略", expanded=True):
        variant = st.selectbox("研究配置", ["B2", "B1", "B0"], format_func=lambda v: {
            "B0": "关键词检索 · B0", "B1": "混合检索 · B1", "B2": "混合检索 + 核验 · B2"}[v])
        st.caption("推荐 B2：核验每条结论，必要时补充证据并修订一次。")
        timeout = st.slider("研究时间预算（秒）", 60, 600, 240, step=30)
    st.divider()
    st.caption("覆盖公司")
    st.markdown("AAPL · MSFT · NVDA\n\nAMZN · GOOGL")
    st.caption("资料与运行结果保存在本机。")

top, badge = st.columns([4, 1])
with top:
    st.markdown('<div class="eyebrow">EVIDENCE FIRST · 让每条结论有据可查</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">读懂公司动态，从证据开始。</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-copy">把分散的公告和财报整理成一份研究简报。'
                '发现重要事件、核对关键数字，随时回到原文查看依据。</div>', unsafe_allow_html=True)
with badge:
    st.markdown('<span class="pill">本地研究工作台</span>', unsafe_allow_html=True)
    st.caption("原文快照 · 逐条引用 · 有界核验")
page = st.radio("工作区", ["研究工作台", "历史记录", "使用指南"], horizontal=True, key="workspace_nav",
                label_visibility="collapsed")
st.write("")

if page == "历史记录":
    st.subheader("你的研究档案")
    st.caption("恢复已保存的简报、原文证据和核验记录。历史资料以运行时的快照为准。")
    rows = EvidenceStore(root / "evidence.sqlite").list_runs(limit=100)
    if not rows:
        st.info("还没有研究记录。回到研究工作台，生成第一份简报。")
    else:
        lookup = {row["id"]: row for row in rows}
        chosen = st.selectbox("选择历史研究", list(lookup), format_func=lambda rid:
            f"{lookup[rid]['query']['company']} · {lookup[rid]['query']['as_of']} · "
            f"{lookup[rid]['variant']} · {STATUS[lookup[rid]['status']]} · {rid[:8]}")
        if st.button("打开这份研究", key="open_history", type="primary"):
            try:
                st.session_state.result = load_run(root, chosen)
            except (ValueError, OSError, KeyError) as exc:
                st.error(f"无法恢复该记录（{type(exc).__name__}）。文件可能缺失或快照校验未通过。")
        st.dataframe([{"公司": r["query"]["company"], "截止日期": r["query"]["as_of"],
                       "策略": r["variant"], "状态": STATUS[r["status"]],
                       "资料": "真实资料" if r["dataset_kind"] == "real" else "虚构演示",
                       "结论": len((r.get("brief") or {}).get("findings", []))} for r in rows],
                     hide_index=True, width="stretch")
elif page == "使用指南":
    st.subheader("从一个问题，到一份有出处的简报")
    cards(["选择研究对象", "整理并核验", "追溯原文依据"], [
        "选择公司、时间窗口和关注重点。第一次使用，建议从离线演示开始。",
        "系统挑选相关原文，整理结论并检查数字和引用。证据不足会明确显示信息缺口。",
        "在简报中展开每条结论的证据，查看引句、发布日期和原始网页，也可以下载结果。"])
    st.write("")
    with st.expander("三种资料模式有什么区别？", expanded=True):
        st.markdown("**离线演示**：使用虚构资料和确定性抽取，不调用大模型。\n\n"
                    "**已导入资料**：上传项目格式的 JSON 原文快照；真实资料需要模型密钥和 live 依赖。\n\n"
                    "**联网研究**：采集官方原文，需要模型与 Tavily 搜索密钥。")
    with st.expander("如何查看原文、时间线和继续追问？", expanded=True):
        st.markdown("**原文高亮**：点击结论下方的引用，右侧阅读器会定位证据。蓝色标记引用片段，"
                    "黄色标记精确引句；打开“查看完整原文”可以阅读上下文。\n\n"
                    "**事件时间线**：按资料发布日期查看公告与关联结论。发布日期并不等同于事件发生日期。\n\n"
                    "**报告追问**：在“报告追问”页签输入问题，或点击推荐问题。离线演示只摘录原文；"
                    "真实资料模式会调用已配置的模型回答并核验。回答引用也可以点击定位原文。"
                    "对话按报告隔离，只保存在当前浏览器会话，可下载或清空。")
    st.info("流程完成表示程序执行结束。模型核验及规则检查不能替代人工判断；本工具不预测股价，也不执行交易。")
else:
    query, sources, dataset_kind = None, [], "real"
    with st.container(border=True):
        st.subheader("创建一份研究")
        st.caption("选择你关心的公司与资料，我们来整理发生了什么、依据在哪里。")
        if mode == "离线演示":
            dataset, sources, queries = load_corpus(DEMO_DATASET)
            a, b = st.columns([1, 2])
            company = a.selectbox("研究公司", list(COMPANIES), format_func=lambda c: f"{c} · {COMPANY_NAMES[c]}")
            cases = [q for q in queries if q.company == company]
            choice = b.selectbox("演示时间窗口", range(len(cases)), format_func=lambda i:
                f"{cases[i].as_of - timedelta(days=cases[i].window_days - 1)} 至 {cases[i].as_of}"
                f" · {cases[i].window_days} 天 · {cases[i].id}")
            query, dataset_kind = cases[choice], "synthetic_demo"
            st.info("虚构案例演示：文中的数字与事件不代表实际市场情况，无需 API 密钥。")
        elif mode == "已导入资料":
            uploaded = st.file_uploader("上传原文快照（JSON）", type="json", help="包含 sources 和 queries 的项目数据集。")
            if uploaded:
                try:
                    content = uploaded.getvalue()
                    digest = hashlib.sha256(content).hexdigest()
                    path = root / "imports" / st.session_state.workspace_id / f"{digest}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                    dataset, sources, queries = load_corpus(path)
                    dataset_kind = dataset.get("dataset_kind", "real")
                    if dataset_kind not in {"real", "synthetic_demo"} or not queries:
                        raise ValueError("Missing queries or invalid dataset kind")
                    choice = st.selectbox("研究问题", range(len(queries)), format_func=lambda i:
                        f"{queries[i].company} · {queries[i].as_of} · {queries[i].focus}")
                    query = queries[choice]
                    if dataset_kind == "synthetic_demo":
                        st.info("已识别为虚构演示资料，将使用离线演示逻辑。")
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    query = None
                    st.error(f"资料格式不正确（{type(exc).__name__}）。请检查 sources、queries 和日期字段。")
        else:
            a, b, c = st.columns([1.2, 1.2, 1])
            company = a.selectbox("研究公司", list(COMPANIES), format_func=lambda c: f"{c} · {COMPANY_NAMES[c]}")
            as_of = b.date_input("研究截止日期", value=date.today())
            days = c.selectbox("回溯天数", [30, 7])
            focus = st.text_input("你想了解什么？", value="earnings, material announcements and risks",
                                  placeholder="例如：本季度业绩、重要公告与供应链风险")
            if focus.strip():
                query = Query(id=f"live-{company}-{as_of}-{uuid.uuid4().hex[:8]}", company=company,
                              as_of=as_of, window_days=days, focus=focus.strip())
            st.caption("优先搜索公司官方公告和 SEC 资料。历史日期研究仍需核对原文发布时间。")
        if query:
            st.caption(f"研究范围：{COMPANIES[query.company]} · 截止 {query.as_of} · 回溯 {query.window_days} 天")
        demo = dataset_kind == "synthetic_demo"
        missing = prerequisites(live=mode == "联网研究") if not demo and query else []
        if missing:
            st.warning("开始真实研究前，请先完成：\n\n" + "\n".join(f"- {item}" for item in missing))
        generate = st.button("生成研究简报", key="generate", type="primary", disabled=query is None or bool(missing))
    if generate:
        st.session_state.pop("result", None)
        with st.status("正在准备研究…", expanded=True) as progress_box:
            def progress(stage):
                label = STAGES.get(stage, stage)
                progress_box.update(label=label)
                st.write(label)
            started = time.perf_counter()
            try:
                if mode == "联网研究":
                    from finnews.collect import collect_sources
                    progress_box.update(label="正在搜索并采集官方原文…")
                    st.write("正在搜索并采集官方原文…")
                    audit = root / "collections" / f"{uuid.uuid4().hex}.json"
                    sources = asyncio.run(collect_sources(query, audit_path=audit, timeout=timeout))
                    query.source_ids = [s.id for s in sources][:8]
                remaining = timeout - (time.perf_counter() - started)
                if remaining <= 0:
                    raise TimeoutError()
                collection_seconds = time.perf_counter() - started
                record, chunks, output = asyncio.run(research(query, sources, variant=variant, demo=demo,
                    dataset_kind=dataset_kind, output_dir=root, progress=progress, total_timeout_seconds=remaining))
                record.timings["collection_seconds"] = round(collection_seconds, 4) if mode == "联网研究" else 0
                record.timings["total_seconds"] = round(time.perf_counter() - started, 4)
                EvidenceStore(root / "evidence.sqlite").save_run(record)
                (output / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
                st.session_state.result = (record, chunks, [s for s in sources if s.id in query.source_ids], str(output))
                progress_box.update(label=STATUS[record.status], state="error" if record.status == "failed" else "complete",
                                    expanded=record.status == "failed")
            except Exception as exc:
                progress_box.update(label="本次研究未完成", state="error")
                code = getattr(exc, "code", "TIMEOUT" if isinstance(exc, TimeoutError) else type(exc).__name__)
                st.error(f"运行未完成（{code}）。请检查资料与本地配置后重试。")
                if mode == "联网研究":
                    st.caption("本次采集记录保存在 runtime/collections，可用于检查已采集的原文。")
    if "result" not in st.session_state:
        st.markdown('<div class="section-label">你将得到什么</div>', unsafe_allow_html=True)
        cards(["一份清晰的简报", "每条结论的出处", "明确的信息缺口"], [
            "从公告与财报中提取重要事件、经营表现和风险，减少逐篇阅读的时间。",
            "保留原文、发布日期和引用位置。展开结论，直接核对它的依据。",
            "区分已获支持的结论与未经核验的草稿。资料不足时，明确说明。"])

if "result" in st.session_state and page != "使用指南":
    record, chunks, saved_sources, output = st.session_state.result
    mapping = {c.id: c for c in chunks}
    checks = {c.finding_id: c for c in record.checks}
    st.divider()
    st.subheader(f"{COMPANY_NAMES.get(record.query.company, record.query.company)} · 研究简报")
    st.caption(f"{record.query.company} / 截止 {record.query.as_of} / 回溯 {record.query.window_days} 天 / {record.variant}")
    if record.dataset_kind != "real":
        st.info("虚构演示结果 · 以下事件与数字仅用于展示软件流程，不代表真实公司动态。")
    if record.status == "unverified":
        st.warning("这是一份未经完整核验的草稿，请核对原文后使用。")
    elif record.status == "failed":
        st.error("本次流程失败。保留的草稿不能视为通过核验的研究结论。")
    else:
        st.caption("流程已完成；模型与规则检查仍需结合原文和人工判断。")
    metrics = st.columns(4)
    metrics[0].metric("研究状态", STATUS[record.status])
    metrics[1].metric("保留结论", len(record.brief.findings) if record.brief else 0)
    metrics[2].metric("选用证据", f"{len(record.selected_ids)} 段")
    metrics[3].metric("总耗时", f"{record.timings.get('total_seconds', 0):.2f} 秒")
    brief_tab, timeline_tab, chat_tab, evidence_tab, trace_tab = st.tabs(
        ["研究简报", "事件时间线", "报告追问", "证据资料库", "运行详情"])
    with brief_tab:
        report_column, original_reader = st.columns([1.15, 1], gap="large")
        with report_column:
            st.caption("点击结论下方的引用，右侧会定位原文。黄色高亮为精确引句，蓝色为引用片段。")
            if record.brief and record.brief.findings:
                for finding in record.brief.findings:
                    check = checks.get(finding.id)
                    with st.container(border=True):
                        label = ("已获模型与规则支持" if record.dataset_kind == "real" else "通过演示规则检查") \
                            if check and check.status == "supported" else "待核对"
                        st.caption(f"{finding.id} · {label}")
                        st.write(finding.text)
                        for index, cid in enumerate(dict.fromkeys(finding.evidence_ids), 1):
                            if cid in mapping:
                                st.button(f"引用 {index} · {mapping[cid].title}",
                                    key=f"report_cite_{record.id}_{finding.id}_{cid}",
                                    help="在右侧原文阅读器定位并高亮这条证据", on_click=focus_reference,
                                    args=(record.id, cid, check.quotation if check else ""))
                        with st.expander(f"查看这条结论的证据 · {len(finding.evidence_ids)} 段"):
                            if check and check.quotation:
                                st.markdown("**核验引句**")
                                st.write(check.quotation)
                            for cid in finding.evidence_ids:
                                if cid in mapping:
                                    chunk = mapping[cid]
                                    st.write(chunk.title)
                                    background = (chunk.published_at and chunk.published_at <
                                                  record.query.as_of - timedelta(days=record.query.window_days - 1))
                                    st.caption(f"发布日期：{chunk.published_at or '未知'} · {'历史背景' if background else '窗口内资料'}")
                                    st.write(chunk.text)
                                    safe_link("打开原始网页", chunk.url)
                            if check and check.original_spans:
                                st.caption("引句位置：" + "；".join(f"{s['source_id']} [{s['start']}, {s['end']})"
                                                                for s in check.original_spans))
            else:
                st.info("本次没有可保留的研究结论。请查看信息缺口，或补充相关原文后重试。")
            if record.brief and record.brief.limitations:
                with st.expander("信息缺口与研究限制", expanded=True):
                    for limitation in record.brief.limitations:
                        st.write(f"• {limitation}")
            a, b = st.columns(2)
            a.download_button("下载研究简报", render_brief(record, chunks), f"{record.query.company}-brief.md", "text/markdown")
            b.download_button("下载完整运行记录", record.model_dump_json(indent=2), f"{record.query.company}-run.json", "application/json")
        with original_reader:
            render_reader(record, chunks, saved_sources)
    with timeline_tab:
        render_timeline(record, chunks, saved_sources)
    with chat_tab:
        render_followups(record, chunks, saved_sources)
    with evidence_tab:
        st.caption("这里展示本次运行保存的原文快照。引句偏移基于该快照计算。")
        search = st.text_input("搜索证据", placeholder="输入标题、关键词或来源 ID", key="evidence_search")
        only_selected = st.checkbox("只看选用的证据", value=True)
        shown = [c for c in chunks if (not only_selected or c.id in record.selected_ids)
                 and (not search or search.lower() in f"{c.title} {c.text} {c.source_id}".lower())]
        st.caption(f"共 {len(shown)} 个片段")
        for chunk in shown:
            with st.expander(f"{chunk.title} · {chunk.published_at or '日期未知'} · {chunk.id}"):
                st.write(chunk.text)
                safe_link("查看来源网页", chunk.url)
                st.caption(f"原文位置 [{chunk.start}, {chunk.end}) · 来源 {chunk.source_id}")
        if any(s.published_at is None for s in saved_sources):
            st.warning("部分原文缺少可信发布日期，已保存但不参与窗口内事件检索。")
        if saved_sources:
            st.download_button("下载本次原文快照", json.dumps([s.model_dump(mode="json") for s in saved_sources],
                               ensure_ascii=False, indent=2), "sources.json", "application/json")
        else:
            st.caption("旧版运行未单独保存原文快照，仅能查看当时保存的片段。")
    with trace_tab:
        if record.error:
            st.error(f"{record.error_code or 'ERROR'} · {record.error}")
            st.caption(f"失败阶段：{record.error_stage or '未知'} · {'可重试' if record.retryable else '请检查输入与配置'}")
        st.markdown("**执行过程**")
        st.dataframe([{"阶段": STAGES.get(t["state"], t["state"]), "累计秒数": t["elapsed_seconds"]}
                      for t in record.trace], hide_index=True, width="stretch")
        with st.expander("技术记录与快照指纹"):
            st.json({"query": record.query.model_dump(mode="json"), "encoder": record.encoder,
                     "source_snapshots": record.source_snapshots, "timings": record.timings,
                     "checks": [c.model_dump() for c in record.checks], "trace": record.trace, "calls": record.calls})
        st.caption(f"本地输出：{output}")
st.markdown('<div class="footer">◈ FinNews Agent · 金融资料研究与证据整理工具</div>', unsafe_allow_html=True)
