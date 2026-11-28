"""Evidence-linked views. Figures remain tied to exact report sentences."""
import re
from html import escape
from collections import Counter
from urllib.parse import urlsplit

import altair as alt
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as embed_html

from .financials import LABELS, financial_observations
from .market import monthly_closes
from .peer_view import company_dashboard_data, peer_dashboard_html
from .workspace import render_timeline

KINDS = {"official": "公司披露", "regulator": "监管文件", "transcript": "电话会",
         "media": "媒体报道", "industry": "行业研究", "other": "其他资料"}


def render_market(data):
    st.subheader(f"{data['symbol']} · 市场行情")
    left, right = st.columns([1, 3])
    left.metric(f"最新可用价格 · {data['currency']}",
                f"{data['price']:,.2f}" if data.get("price") is not None else "暂无")
    left.caption(f"交易所：{data['exchange']}\n\n行情时间：{data['as_of']}")
    left.markdown(f"[Yahoo Finance 来源]({data['source']})")
    left.caption("行情独立于研究截止日。价格为行情源的收盘价，第三方行情可能延迟。")
    if not data["rows"]:
        return
    with right:
        frequency = st.radio("收盘价周期", ["按月", "按日"], horizontal=True, key=f"market-frequency-{data['symbol']}")
        daily = pd.DataFrame(data["rows"])
        monthly = pd.DataFrame(data.get("monthly") or monthly_closes(data["rows"]))
        frame = monthly if frequency == "按月" else daily
        label = "月末收盘价" if frequency == "按月" else "日收盘价"
        x_title = "交易月份" if frequency == "按月" else "交易日"
        st.caption(f"近三年 · {daily['date'].min()[:10]} 至 {daily['date'].max()[:10]} · "
                   f"{len(monthly)} 个月份、{len(daily)} 个交易日")
        chart = alt.Chart(frame).mark_line(color="#2dd4bf", point=frequency == "按月").encode(
            x=alt.X("date:T", title=x_title, axis=alt.Axis(format="%Y-%m")),
            y=alt.Y("close:Q", title=f"{label}（{data['currency']}）", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("date:T", title="收盘交易日", format="%Y-%m-%d"),
                     alt.Tooltip("close:Q", title=label, format=",.2f")]
        ).properties(height=265).interactive(bind_y=False)
        st.altair_chart(chart, width="stretch")
        if frequency == "按月":
            st.caption("每月取最后一个已返回的交易日。当月尚未结束时，显示截至最近交易日的价格。")
    with st.expander("查看行情数据与下载"):
        st.dataframe(frame.iloc[::-1], hide_index=True, width="stretch",
                     column_config={"date": "收盘交易日", "month": "月份", "close": label, "volume": "成交量"})
        st.download_button("下载月度行情 CSV", monthly.to_csv(index=False), f"{data['symbol']}-monthly-prices.csv")
        st.download_button("下载日度行情 CSV", daily.to_csv(index=False), f"{data['symbol']}-daily-prices.csv")


def numeric_evidence(record, chunks):
    lookup = {c.id: c for c in chunks}
    rows = []
    supported = {c.finding_id for c in record.checks if c.status == "supported"}
    for finding in record.brief.findings if record.brief else []:
        if finding.id not in supported:
            continue
        for match in re.finditer(r"(?:[$€£]\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:billion|million))?|\d+(?:\.\d+)?%)", finding.text):
            raw = match.group()
            number = float(re.search(r"\d[\d,]*(?:\.\d+)?", raw).group().replace(",", ""))
            unit = re.sub(r"\d[\d,]*(?:\.\d+)?", "", raw).strip()
            source = next((lookup[cid] for cid in finding.evidence_ids if cid in lookup
                           and re.sub(r"\s+", "", raw) in re.sub(r"\s+", "", lookup[cid].text)), None)
            if source:
                rows.append({"结论": finding.id, "数值": number, "单位": unit, "原始数值": raw,
                             "上下文": finding.text, "来源": source.url})
    return rows


def render_research_views(record, sources, chunks):
    numbers, timeline, library = st.tabs(["财务对比", "事件与披露时间线", "分类资料库"])
    with library:
        counts = Counter(KINDS.get(s.source_kind, "其他资料") for s in sources)
        external = sum(s.source_kind in {"media", "industry", "transcript"} for s in sources)
        st.caption(f"共 {len(sources)} 篇材料，其中媒体、行业与电话会资料 {external} 篇。"
                   "财报用于核对数字，外部资料用于补充经营背景与不同观点；同一发布方的转载不等于独立证据。")
        if not any(s.source_kind in {"media", "industry"} for s in sources):
            st.info("本次缺少可读取的媒体或行业材料，对竞争格局与外部争议的覆盖仍有限。")
        if counts:
            st.bar_chart(pd.DataFrame([{"资料类型": k, "文档数": v} for k, v in counts.items()]).set_index("资料类型"))
        selected = st.multiselect("筛选资料类型", list(counts), default=list(counts))
        keyword = st.text_input("搜索材料标题或正文", placeholder="例如：现金流、guidance、风险")
        for source in sources:
            kind = KINDS.get(source.source_kind, "其他资料")
            if kind not in selected or (keyword and keyword.casefold() not in (source.title + source.text).casefold()):
                continue
            with st.expander(f"{kind} · {source.published_at or '日期待确认'} · {source.title}"):
                st.caption(f"{source.publisher} · 日期状态：{source.date_status} · {len(source.text):,} 字符")
                st.markdown(f"[阅读原文]({source.url})")
                st.text(source.text[:5000])
                st.download_button("下载完整材料", source.text, source.id + ".txt", key="material-" + source.id)
    with timeline:
        st.caption("从早到晚排列，箭头只表示时间顺序。日期为文献披露日，不自动当作事件发生日；同日材料归在同一节点。")
        st.markdown(timeline_html(record, sources, chunks), unsafe_allow_html=True)
        with st.expander("按节点查看引用与原文"):
            render_timeline(record, chunks, sources)
        undated = [s for s in sources if s.published_at is None]
        if undated:
            with st.expander(f"日期待确认 · {len(undated)} 篇（未放入时间轴）"):
                for source in undated:
                    st.write(source.title)
                    st.link_button("阅读原文", source.url)
    with numbers:
        render_financial_panel(record.financials)


def render_financial_panel(data):
    if not data.get("disclosures") and not data.get("official_reports"):
        _render_annual_panel(data)
        return
    monthly, annual = st.tabs(["按月看财报", "年度及同行对比"])
    with monthly:
        if data.get("disclosures"):
            render_monthly_disclosures(data)
        if reports := data.get("official_reports"):
            st.markdown("#### 官方财报与业绩披露")
            st.caption("下列为官方原文入口。搜索索引提供的日期仅用于导航，实际发布日期以原件为准。")
            st.dataframe([{"披露月份": row["filed"][:7] if row["filed"] else "日期待核实",
                           "文件": row["title"], "财报原文": row["url"]} for row in reports],
                         hide_index=True, column_config={"财报原文": st.column_config.LinkColumn(
                             "财报原文", display_text="打开原文")}, width="stretch")
        if not data.get("disclosures"):
            st.info("可从上面的原文查看详细数据。当前还没有可绘图的结构化金额。")
    with annual:
        _render_annual_panel(data)


def render_monthly_disclosures(data):
    st.subheader(f"{data['entity']} · 财报披露月份")
    st.caption("月份按原始财报的发布日期排列。金额对应原表的三个月、半年、九个月或全年。"
               "没有披露的月份不补数，累计数与单季数分开标示。")
    releases = sorted(data["disclosures"], key=lambda row: (row["filed"], row["months"]), reverse=True)
    period_names = {3: "单季 · 3 个月", 6: "累计 · 6 个月", 9: "累计 · 9 个月", 12: "完整财年"}
    newest_annual = next((row for row in releases if row["months"] == 12), None)
    if newest_annual:
        st.link_button(f"打开 {newest_annual['end'][:4]} 年度财报原文", newest_annual["url"])
    controls = st.columns(3)
    periods = list(dict.fromkeys(period_names[row["months"]] for row in releases))
    chosen_year = controls[0].selectbox("披露年份", ["全部年份", *sorted({r["filed"][:4] for r in releases}, reverse=True)])
    chosen_periods = controls[1].multiselect("报告期", periods, default=periods)
    metric_keys = [key for key in ("revenue", "net_income", "operating_cash_flow", "operating_profit", "gross_profit")
                   if any(key in row for row in releases)]
    labels = {**LABELS, "gross_profit": "毛利"}
    metric = controls[2].selectbox("图表指标", metric_keys, format_func=labels.__getitem__)
    relevant = [row for row in releases if (chosen_year == "全部年份" or row["filed"].startswith(chosen_year))
                and period_names[row["months"]] in chosen_periods]
    if not relevant:
        st.info("当前筛选范围内没有已收录的财报。")
        return
    table = pd.DataFrame([{"披露月份": row["filed"][:7], "披露日": row["filed"],
                          "报告期": period_names[row["months"]], "起始日": row["start"], "截至日": row["end"],
                          "币种": row["currency"], **{name: row[key] / 1e6 if key in row else None
                                                      for key, name in labels.items()},
                          "财报原文": row["url"]} for row in relevant])
    chart_rows = table.dropna(subset=[labels[metric]])
    if not chart_rows.empty:
        chart = alt.Chart(chart_rows).mark_circle(size=95).encode(
            x=alt.X("披露日:T", title="披露月份", axis=alt.Axis(format="%Y-%m")),
            y=alt.Y(f"{labels[metric]}:Q", title=f"{labels[metric]} · 百万", scale=alt.Scale(zero=False)),
            color=alt.Color("报告期:N", title="报告期"),
            tooltip=["披露月份:N", "披露日:N", "报告期:N", "起始日:N", "截至日:N", "币种:N",
                     alt.Tooltip(f"{labels[metric]}:Q", format=",.1f")]
        ).properties(height=255).interactive(bind_y=False)
        st.altair_chart(chart, width="stretch")
    else:
        st.info("所选财报未对该指标披露可对齐的金额。")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "财报原文": st.column_config.LinkColumn("财报原文", display_text="打开原文"),
    })
    st.download_button("下载按月整理的财报 CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       f"{data['symbol']}-financial-disclosures.csv", "text/csv")


def _render_annual_panel(data):
    peers = data.get("peer_comparison")
    comparison = peers if peers and peers.get("rows") else company_dashboard_data(data)
    if comparison:
        dashboard = peer_dashboard_html(comparison)
        embed_html(dashboard, height=700, scrolling=True)
        with st.expander("计算口径与离线版"):
            if peers and peers.get("rows"):
                st.caption("同行滚动数据使用上一完整财年加本财年至今、再减上年同期。")
            st.caption("营收同比比较相邻 12 个月。毛利率为毛利除以营收。")
            st.download_button("下载交互图（离线 HTML）", dashboard, f"{data['symbol']}-financials.html", "text/html")
    render_financials(data)


def timeline_html(record, sources, chunks):
    lookup = {c.id: c for c in chunks}
    supported = {c.finding_id for c in record.checks if c.status == "supported"}
    findings = [f for f in (record.brief.findings if record.brief else []) if f.id in supported]
    pool = set(record.query.source_ids)
    dated = [s for s in sources if s.id in pool and s.company == record.query.company
             and s.published_at is not None and s.published_at <= record.query.as_of]
    dates = sorted({s.published_at for s in dated})
    sections = []
    for day in dates:
        cards = []
        for source in [s for s in dated if s.published_at == day]:
            related = [f for f in findings if any(cid in lookup and lookup[cid].source_id == source.id
                                                for cid in f.evidence_ids)]
            summary = " ".join(f.text for f in related[:2]) if related else source.text[:260]
            label = "关联研究结论" if related else "原文摘录 · 尚无已核验关联结论"
            url = source.url if urlsplit(source.url).scheme in {"http", "https"} else "#"
            status = "日期已核对" if source.date_status == "verified" else "估计发布日期"
            cards.append(f'<article class="fn-event"><div class="fn-event-meta">'
                         f'{escape(KINDS.get(source.source_kind, "其他资料"))} · {escape(source.publisher)} · {status}</div>'
                         f'<h4>{escape(source.title)}</h4><small>{label}</small><p>{escape(summary)}</p>'
                         f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                         '查看对应原文 ↗</a></article>')
        sections.append(f'<section class="fn-node"><div class="fn-node-date"><b>{day}</b>'
                        f'<span>● →</span></div><div class="fn-event-stack">{"".join(cards)}</div></section>')
    css = """<style>
    .fn-timeline{padding:12px 4px;color:var(--text-color,#f3f3f4)}.fn-node{display:grid;grid-template-columns:150px 1fr;gap:20px}
    .fn-node-date{display:flex;align-items:flex-start;justify-content:space-between;padding-top:18px;font-size:14px}
    .fn-node-date span{color:#f5a0a7}.fn-event-stack{border-left:2px solid #573035;padding:0 0 22px 24px}
    .fn-event{background:var(--surface,#151517);border:1px solid var(--line,#383538);border-radius:12px;padding:18px 22px;margin-bottom:12px}
    .fn-event h4{font-size:17px;margin:6px 0 14px;line-height:1.5}.fn-event p{line-height:1.8;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere}
    .fn-event-meta,.fn-event small{color:#aaa5a7;font-size:12px}.fn-event a{color:#f5a0a7;font-weight:650}
    .fn-time-arrow{margin-left:164px;color:#f5a0a7;font-size:22px;margin-top:-18px;margin-bottom:8px}
    @media(max-width:640px){.fn-node{grid-template-columns:1fr;gap:8px}.fn-node-date{justify-content:flex-start;gap:18px}.fn-time-arrow{margin-left:4px}}
    </style>"""
    return css + '<div class="fn-timeline">' + '<div class="fn-time-arrow">↓</div>'.join(sections) + '</div>'


def render_financials(data):
    if not data.get("rows"):
        st.info(data.get("message", "这份历史报告尚未保存年度财务数据，可使用上方补充按钮获取。"))
        return
    st.subheader(f"{data['entity']} · 年度财务全景")
    st.caption(f"{data['provider']} · {data['basis']} · 披露截止日 {data['as_of']}。"
               "按完整财年比较，不混入单季、半年累计或新闻数字；展示的是报表币种，不一定是股票交易币种。")
    controls = st.columns([3, 1])
    years = [r["end"] for r in data["rows"]]
    selected = controls[0].multiselect("财年结束日期", years, default=years)
    unit = controls[1].selectbox("金额单位", ["百万", "十亿"])
    divisor = 1e6 if unit == "百万" else 1e9
    axis = f"{data['currency']} · {unit}"
    rows = [r for r in data["rows"] if r["end"] in selected]
    if not rows:
        st.info("选择至少一个财年以显示对比。")
        return
    latest = rows[-1]
    st.caption(f"以下概览对应 {latest['start']} → {latest['end']}；同比基于相邻完整财年，不受显示筛选影响。")
    cols = st.columns(4)
    for col, metric in zip(cols, ("revenue", "net_income", "operating_cash_flow", "free_cash_flow"), strict=True):
        growth = latest["yoy"].get(metric)
        col.metric(f"{LABELS[metric]} · {axis}", f"{latest[metric]/divisor:,.1f}" if metric in latest else "未披露",
                   f"{growth:+.1f}% 同比" if growth is not None else None)
    long = [{"财年": r["end"], "指标": LABELS[k], "金额": r[k] / divisor,
             "起始日": r["start"], "财报提交日": r["filed"], "来源": r["url"]}
            for r in rows for k in LABELS if k in r]
    frame = pd.DataFrame(long)
    colors = alt.Scale(domain=list(LABELS.values()),
                       range=["#2563eb", "#7c3aed", "#0f766e", "#0891b2", "#f59e0b", "#059669"])

    def chart(metrics, title):
        subset = frame[frame["指标"].isin([LABELS[k] for k in metrics])]
        if subset.empty:
            st.info(f"{title}：缺少可对齐数据")
            return
        bars = alt.Chart(subset).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("财年:N", title="财年结束日期", sort=selected, axis=alt.Axis(labelAngle=-20)),
            xOffset="指标:N", y=alt.Y("金额:Q", title=axis),
            color=alt.Color("指标:N", scale=colors, legend=alt.Legend(orient="bottom")),
            tooltip=["财年:N", "起始日:N", "指标:N", alt.Tooltip("金额:Q", title=axis, format=",.2f"), "财报提交日:N"],
        ).properties(title=title, height=290)
        st.altair_chart(bars, width="stretch")

    performance, cash, ratios, detail = st.tabs(["收入与盈利", "现金流与投入", "同比与转化", "财务底表与出处"])
    with performance:
        left, right = st.columns(2)
        with left:
            chart(["revenue"], "收入规模 · 各完整财年")
        with right:
            chart(["operating_profit", "net_income"], "营业利润与净利润")
        st.caption("收入与利润分开绘制，避免收入规模遮蔽利润变化；两张图的纵轴尺度可能不同。")
    with cash:
        chart(["operating_cash_flow", "capex", "free_cash_flow"], "现金产生、固定资产投入与剩余现金")
        if all(k in latest for k in ("operating_cash_flow", "capex", "free_cash_flow")):
            cfo, capex, fcf = (latest[k] / divisor for k in ("operating_cash_flow", "capex", "free_cash_flow"))
            bridge = pd.DataFrame([{"项目": "经营现金流", "起点": 0, "终点": cfo, "贡献": cfo},
                                   {"项目": "减：资本开支", "起点": cfo, "终点": fcf, "贡献": -capex},
                                   {"项目": "自由现金流", "起点": 0, "终点": fcf, "贡献": fcf}])
            st.altair_chart(alt.Chart(bridge).mark_bar(size=65).encode(
                x=alt.X("项目:N", sort=list(bridge["项目"]), title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("起点:Q", title=axis), y2="终点:Q",
                color=alt.Color("项目:N", scale=alt.Scale(range=["#0891b2", "#f59e0b", "#059669"]), legend=None),
                tooltip=["项目:N", alt.Tooltip("贡献:Q", format=",.2f", title=axis)]
            ).properties(title=f"{latest['end']} · 自由现金流形成", height=250), width="stretch")
        st.caption("自由现金流 = 经营现金流 − 购置物业、厂房和设备的现金支出。此处不扣除并购、无形资产或其他投资，不等同于公司调整后口径。")
    with ratios:
        growth_rows = [{"财年": r["end"], "指标": LABELS[k], "同比 %": v} for r in rows for k, v in r["yoy"].items()
                       if k in {"revenue", "net_income", "operating_cash_flow"}]
        if growth_rows:
            st.altair_chart(alt.Chart(pd.DataFrame(growth_rows)).mark_bar().encode(
                x=alt.X("财年:N", sort=selected), xOffset="指标:N", y="同比 %:Q",
                color=alt.Color("指标:N", scale=colors),
                tooltip=["财年:N", "指标:N", alt.Tooltip("同比 %:Q", format="+.1f")]
            ).properties(height=260, title="收入、净利润与经营现金流同比"), width="stretch")
        ratio_rows = [{"财年": r["end"], "净利率 %": r.get("net_margin"),
                       "经营现金流 / 净利润": r.get("cash_conversion")} for r in rows]
        st.dataframe(pd.DataFrame(ratio_rows), hide_index=True, width="stretch")
        st.caption("上年数值为零或负数、财年不连续时不显示同比。净利润不为正时不计算现金转化倍数。比率不代表因果关系。")
    with detail:
        table = [{"财年起始": r["start"], "财年结束": r["end"],
                  **{LABELS[k]: r[k] / divisor if k in r else None for k in LABELS},
                  "币种": r["currency"], "单位": unit, "提交日": r["filed"], "财报": r["url"]} for r in rows]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                     column_config={"财报": st.column_config.LinkColumn("原始财报")})
        st.download_button("下载财务对比 CSV", pd.DataFrame(table).to_csv(index=False).encode("utf-8-sig"),
                           f"{data['symbol']}-annual-financials.csv")
        st.download_button("下载财务快照与字段出处", __import__("json").dumps(data, ensure_ascii=False, indent=2),
                           f"{data['symbol']}-financial-snapshot.json")
        st.caption("每行取同一份披露的同一期间数值。下载快照可查看原始标签、金额和财报链接。")
    with st.expander("财务读数与需要进一步解释的问题", expanded=True):
        for observation in financial_observations({**data, "rows": rows}):
            st.write("• " + observation)
        st.link_button("查看本财年原始披露", latest["url"])
