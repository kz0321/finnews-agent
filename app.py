"""Run with: streamlit run app.py"""
import asyncio
from datetime import date
from pathlib import Path

import streamlit as st

from finnews.models import COMPANIES, Query
from finnews.pipeline import render_brief
from finnews.service import DEMO_DATASET, data_dir, load_corpus, research

st.set_page_config(page_title="FinNews Agent", page_icon="📄", layout="wide")
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --background-color: #0b0b0d;
        --secondary-background-color: #151517;
        --text-color: #f3f3f4;
        --primary-color: #df2935;
        --red: #df2935;
        --red-hover: #f0444f;
        --muted: #aaa5a7;
        --surface: #151517;
        --line: #383538;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(153, 20, 33, 0.12), transparent 36rem),
            var(--background-color);
        color: var(--text-color);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 11, 13, 0.9);
    }

    [data-testid="stMain"] .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    [data-testid="stMain"] {
        color: var(--text-color);
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
        color: var(--text-color);
    }

    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #1a090b 0%, #100d0e 58%, #0b0b0d 100%);
        border-right: 1px solid #3c1b20;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] p {
        color: #eaf3f3;
    }

    [data-testid="stSidebar"] hr {
        border-color: #482127;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.34rem 0.55rem;
        border-radius: 0.55rem;
    }

    [data-testid="stSidebar"] input[type="radio"],
    [data-testid="stMain"] input[type="radio"],
    [data-testid="stMain"] input[type="checkbox"] {
        accent-color: var(--red);
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.25rem 0 1.15rem;
        color: #f5fbfb;
    }

    .brand-mark {
        display: grid;
        width: 2.55rem;
        height: 2.55rem;
        place-items: center;
        border: 1px solid rgba(239, 68, 79, 0.45);
        border-radius: 0.8rem;
        background: rgba(190, 24, 39, 0.18);
        color: #ff6b75;
        font-size: 1.2rem;
        font-weight: 800;
    }

    .brand-name {
        font-size: 1.06rem;
        font-weight: 750;
        letter-spacing: 0.01em;
    }

    .brand-caption {
        margin-top: 0.12rem;
        color: #c4a5a8;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 0.9rem;
        background: rgba(21, 21, 23, 0.72);
    }

    [data-testid="stAlert"] {
        border: 1px solid #56252b;
        border-radius: 0.8rem;
        background: #211114 !important;
        color: #f3dfe1;
    }

    [data-testid="stAlert"] > div,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
        background: #211114 !important;
    }

    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: #f3dfe1;
    }

    [data-testid="stAlert"] svg {
        color: #ff6b75;
    }

    [data-testid="stMetric"] {
        min-height: 7rem;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 0.85rem;
        background: var(--surface);
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: var(--text-color);
    }

    [data-testid="stMain"] [data-baseweb="select"] > div,
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea {
        border-color: var(--line);
        background-color: #171719;
        color: var(--text-color);
    }

    [data-baseweb="menu"] {
        border: 1px solid var(--line);
        background: #171719;
    }

    [role="option"][aria-selected="true"] {
        background: #3a151a;
    }

    [data-testid="stMain"] .stButton > button {
        min-height: 2.8rem;
        border: 1px solid #a91f2a;
        border-radius: 0.7rem;
        background: linear-gradient(110deg, #a91f2a 0%, #d52d39 100%);
        color: #ffffff;
        font-weight: 700;
        transition: background 120ms ease, transform 120ms ease;
    }

    [data-testid="stMain"] .stButton > button:hover {
        border-color: var(--red-hover);
        background: linear-gradient(110deg, #c52230 0%, var(--red-hover) 100%);
        color: #ffffff;
        transform: translateY(-1px);
    }

    [data-testid="stMain"] .stDownloadButton > button {
        border: 1px solid #59242a;
        border-radius: 0.7rem;
        background: #191416;
        color: #f1e7e8;
    }

    [data-testid="stMain"] .stDownloadButton > button:hover {
        border-color: var(--red);
        color: #ffffff;
    }

    [data-testid="stTabs"] [role="tab"] {
        color: var(--muted);
    }

    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: #ff6b75;
    }

    [data-testid="stExpander"] {
        overflow: hidden;
        border-color: var(--line);
        border-radius: 0.75rem;
        background: var(--surface);
    }

    [data-testid="stMain"] a {
        color: #ff6b75;
    }

    @media (max-width: 700px) {
        [data-testid="stMain"] .block-container {
            padding: 1rem 1rem 2.5rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
root = data_dir()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">F</div>
            <div>
                <div class="brand-name">FinNews Agent</div>
                <div class="brand-caption">Evidence-first research</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.header("研究设置")
    mode = st.radio("资料模式", ["离线演示", "已导入资料", "联网研究"])
    variant = st.selectbox("研究配置", ["B2", "B1", "B0"],
        format_func=lambda v: {"B0": "B0 · 关键词检索", "B1": "B1 · 混合检索", "B2": "B2 · 混合检索与核验"}[v])
    st.caption("B0/B1 输出未经核验的草稿。B2 的模型核验也不能替代人工判断。")

st.title("FinNews Agent")
st.caption("金融新闻研究 · 原文证据 · 混合检索 · 有界核验")

sources, query, dataset_kind = [], None, "real"
if mode == "离线演示":
    dataset, sources, queries = load_corpus(DEMO_DATASET)
    with st.container(border=True):
        st.subheader("离线演示")
        st.info("使用虚构案例和确定性逻辑，不调用模型；结果只演示软件流程，不代表真实市场情况。")
        choice = st.selectbox("选择研究案例", range(len(queries)),
                              format_func=lambda i: f"{queries[i].company} · {queries[i].as_of} · {queries[i].id}")
    query = queries[choice]
    dataset_kind = "synthetic_demo"
elif mode == "已导入资料":
    with st.container(border=True):
        st.subheader("导入资料快照")
        st.caption("在固定原文资料上运行 DeepSeek 和本地 MiniLM 检索。")
        uploaded = st.file_uploader("选择 JSON 资料文件", type="json")
        if uploaded:
            try:
                # Save a fixed server-side name, never a client-supplied path.
                path = root / "imported-corpus.json"
                path.write_bytes(uploaded.getvalue())
                dataset, sources, queries = load_corpus(path)
                choice = st.selectbox("选择研究问题", range(len(queries)),
                                      format_func=lambda i: queries[i].id)
                query = queries[choice]
                dataset_kind = dataset.get("dataset_kind", "real")
            except (ValueError, KeyError, IndexError) as exc:
                st.error(f"资料格式不正确：{type(exc).__name__}")
else:
    with st.container(border=True):
        st.subheader("联网研究")
        st.caption("通过 GPT Researcher 采集原文，再使用本地检索和 DeepSeek 生成简报。")
        cols = st.columns([1.1, 1, 0.7])
        company = cols[0].selectbox("研究公司", list(COMPANIES),
                                    format_func=lambda c: f"{c} · {COMPANIES[c]}")
        as_of = cols[1].date_input("截止日期", value=date.today())
        days = cols[2].selectbox("回溯窗口", [30, 7], format_func=lambda d: f"{d} 天")
        focus = st.text_input("研究重点", value="earnings, material announcements and risks")
        query = Query(id=f"live-{company}-{as_of}", company=company, as_of=as_of, window_days=days, focus=focus)

st.markdown("#### 运行研究")
if st.button("生成研究简报", type="primary", disabled=query is None, use_container_width=True):
    with st.spinner("正在采集或检索证据并生成简报…"):
        try:
            if mode == "联网研究":
                from finnews.collect import collect_sources
                sources = asyncio.run(collect_sources(query, audit_path=root / "collection-audit.json"))
                query.source_ids = [s.id for s in sources][:8]
            record, chunks, output = asyncio.run(research(query, sources, variant=variant,
                demo=mode == "离线演示", dataset_kind=dataset_kind, output_dir=root))
            st.session_state["result"] = (record, chunks, sources, str(output))
        except Exception as exc:
            st.error(f"运行未完成（{type(exc).__name__}）。请检查本地 .env、可用资料及安装的 live 依赖。")

if "result" in st.session_state:
    record, chunks, saved_sources, output = st.session_state["result"]
    metrics = st.columns(4)
    metrics[0].metric("状态", record.status)
    metrics[1].metric("证据片段", len(record.selected_ids))
    metrics[2].metric("生成阶段请求记录", len(record.calls))
    metrics[3].metric("耗时", f"{record.timings.get('total_seconds', 0):.2f} s")
    brief_tab, evidence_tab, trace_tab = st.tabs(["📝 研究简报", "🔎 原文证据", "📊 运行记录"])
    with brief_tab:
        markdown = render_brief(record, chunks)
        with st.container(border=True):
            st.markdown(markdown)
        downloads = st.columns(2)
        downloads[0].download_button("下载研究简报", markdown, "finnews-brief.md", "text/markdown",
                                     use_container_width=True)
        downloads[1].download_button("下载运行记录", record.model_dump_json(indent=2),
                                    "finnews-run.json", "application/json", use_container_width=True)
    with evidence_tab:
        checks = {c.finding_id: c for c in record.checks}
        shown_ids = set(record.selected_ids)
        if record.brief:
            shown_ids.update(cid for finding in record.brief.findings for cid in finding.evidence_ids)
        for chunk in chunks:
            if chunk.id in shown_ids:
                with st.expander(f"{chunk.title} · {chunk.published_at} · {chunk.id}"):
                    st.write(chunk.text)
                    st.markdown(f"[查看来源]({chunk.url})")
                    st.caption(f"原文偏移 [{chunk.start}, {chunk.end}) · 来源 ID {chunk.source_id}")
        undated = [s for s in saved_sources if s.published_at is None]
        if undated:
            st.warning(f"{len(undated)} 篇资料缺少可信发布日期，已保存但不能作为窗口内事件证据。")
        if checks:
            st.dataframe([c.model_dump() for c in checks.values()], use_container_width=True)
    with trace_tab:
        st.json({"query": record.query.model_dump(mode="json"), "encoder": record.encoder,
                 "dataset_kind": record.dataset_kind, "timings": record.timings, "trace": record.trace,
                 "calls": record.calls})
        st.caption(f"本地输出：{Path(output)}")
else:
    with st.container(border=True):
        st.markdown("### 准备开始")
        st.write("选择研究案例后即可生成简报。结论会关联原文片段；未通过核验的内容会被修订或标为信息缺口。")
