# FinNews Agent

基于 [GPT Researcher](https://github.com/assafelovic/gpt-researcher) 的金融新闻研究课程项目。
输入公司、截止日期、7/30 天窗口和研究重点，输出附原文证据的简报。

**支持 DeepSeek API，不需要 OpenAI key。** 本地演示无需任何密钥。
真实研究使用 GPT Researcher 采集/写作、CPU MiniLM 检索，以及同一个托管模型进行核验和修订。

作者：Xu Kaizhi、Liu Hangxu、Zhang Yiqun、Fu Xuanyu、Guo Xinrui。

## 功能

- 五家公司：AAPL、MSFT、NVDA、AMZN、GOOGL；限定候选资料池与时间窗口。
- BM25、MiniLM 语义检索和 RRF 融合；最多 8 个片段，通常每来源 3 个；
  候选池不超过 2 个来源时允许单来源最多 8 个，以便窄池召回。背景最多 2 个。
- SQLite 保存原文、日期、内容哈希、片段偏移、查询、状态转换和请求记录。
- Pydantic 结构化结论；检查引用、引句、数字和日期，最多一次本地补充检索与修订。
- Streamlit 证据面板、批量 CLI、盲评导出和人工评分统计。
- 点击引用定位原文并高亮精确引句；资料发布时间线关联报告结论。
- 基于本报告证据继续追问，离线模式摘录原文，真实模式生成回答后核验。
- B0：关键词草稿；B1：混合检索草稿；B2：混合检索与有界核验。

> 演示语料是自行编写的虚构数据，使用哈希向量和确定性抽取，只验证软件流程。
> 不能据此声称真实金融研究准确率或 MiniLM 的实验效果。实际验证范围见项目报告。

## 快速开始

需要 Python 3.12、3.13 或 3.14，以及 [uv](https://docs.astral.sh/uv/getting-started/installation/)。
CI 在这三个 Python 版本上运行测试。

```bash
git clone https://github.com/kz0321/finnews-agent.git
cd finnews-agent
uv sync --frozen --extra dev
uv run finnews demo
uv run streamlit run app.py
```

打开 `http://localhost:8501`，选择“离线演示”，点击“生成研究简报”。
界面包含研究工作台、历史记录和使用指南。每条结论可展开原文证据，
证据资料库支持关键词筛选，历史研究可恢复当时保存的简报与快照。
生成后可点击结论下方的引用，在右侧查看高亮原文；切换“事件时间线”查看按发布日期排列的
资料与关联结论。时间线不推断实际事件日期，未知日期和截止日后的资料不进入时间线。
“报告追问”提供推荐问题与自由输入，支持点击回答引用定位原文、下载和清空对话。
对话按报告隔离，保留在当前浏览器会话中，刷新连接或关闭浏览器后可能丢失。
结果位于 `runtime/runs/<run-id>/`，包含简报、运行记录和原文片段。
不用 uv 时可在 Python 3.12 虚拟环境执行 `python -m pip install -e ".[dev]"`；
完整传递依赖锁定请使用 `uv.lock`。

## DeepSeek 与真实资料

```bash
uv sync --frozen --extra live --extra dev
```

复制 `.env.example` 为 `.env`，仅在本地填写：

```dotenv
LLM_API_KEY=你的DeepSeek密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
TAVILY_API_KEY=你的Tavily密钥
```

`.env` 已被 Git 忽略。DeepSeek 用于生成和核验；Tavily 只用于联网搜索。
MiniLM 首次运行下载模型，之后复用缓存。其他 OpenAI 兼容服务可修改端点和模型名。

已有原文 JSON 快照时，无需 Tavily：

```bash
uv run --extra live finnews run --dataset data/private/corpus.json --query-id your-query-id --variant B2
```

先采集再研究：

```bash
uv run --extra live finnews collect --company AAPL --as-of 2025-11-01 --days 30 --output runtime/apple
uv run --extra live finnews run --dataset runtime/apple/collected.json --variant B2 --output runtime/apple
```

示例日期仅说明命令格式。历史研究须检查发布日期及原文快照；当前网页不能证明其
全部历史内容。日期未知的资料会存储展示，但不能建立窗口内事件。

## 测试与批量实验

```bash
uv run pytest -q
uv run ruff check src tests app.py
uv run finnews batch --demo --split test --output runtime/demo-batch
uv run finnews validate data/demo/dataset.json --strict
```

演示包含 5 个开发、20 个测试案例，批量命令输出 60 份对照结果。正式实验必须另行
准备真实资料并进行人工标注，模型核验标签不作为人工评分。

## 文档

- [项目内容、完成度和验证报告](docs/PROJECT_REPORT.md)
- [部署、使用与故障排查](docs/DEPLOYMENT.md)
- [架构与 proposal 对照](docs/ARCHITECTURE.md)
- [数据、盲评与实验指南](docs/EVALUATION.md)
- [第三方开源声明](THIRD_PARTY_NOTICES.md)

`src/finnews/` 包含模型、采集、检索、存储、核验、评测和 CLI；`app.py` 是界面；
`data/demo/` 是虚构测试语料；`data/evaluation/` 是正式实验材料；`tests/` 是测试；
`runtime/` 保存不入 Git 的运行数据。

`main` 保存验证后的提交；`test` 用于后续更新。两个分支均运行 GitHub Actions。
项目使用 MIT 许可证，原始网页保留其权利。系统不执行交易或价格预测。

## 报告追问的边界

离线演示只做相关原文定位与摘录，不调用模型，也不模拟自然语言推理。
真实资料追问只需要已配置的兼容模型密钥，无需重新搜索或加载 MiniLM。
每次追问在 60 秒共享预算内最多执行回答生成和核验两个逻辑阶段；网络尝试数沿用
供应商适配器的每阶段最多两次。没有额外 JSON 修复或联网补检索。
上下文仅从本报告选用或引用的、同公司且有日期的截止日前片段中选择，最多 6 段、
序列化证据预算为 6000 字节；启用 cl100k 时使用 1500 个代理 token。
来源数量策略与主研究一致：候选池不超过两个来源时每来源最多 8 段，否则最多 3 段；
总数仍最多 6 段，历史背景最多 2 段。
引用或格式无效的回答不会展示；核验不支持的陈述会被省略。
上下文仅包含最近三次用户问题来辅助指代，先前回答不作为新的事实依据。
每报告当前会话最多 20 次追问，可下载并清空继续；追问不会修改原报告或 B0/B1/B2 实验记录。
追问的请求记录在对话中单独展示，模型语义核验仍不能替代人工判断。

## 证据与运行保障

- 核验使用精确原文引句，检查常见英文财务指标与数值、币种、期间、方向的局部对应关系，
  支持 million/billion、百分点/bps 等等价表示，并区分百分比与百分点；
  规则不能证明任意文本的语义正确性。
- 引句位置由程序计算为原文字符偏移，不采用模型提供的偏移。
- 同一来源 ID 的正文、公司、URL、标题与发布日期不可覆盖；修订元数据须使用新的来源 ID。
- 新运行额外保存 `sources.json` 和来源快照指纹。历史恢复会核对快照与片段；
  旧版运行没有独立原文文件时，只能查看保存的片段。
- 模型阶段共享研究时间预算，单阶段预算包含网络重试和等待。采集预算覆盖规划、
  正文下载、重定向和日期提取。正文与发布日期取自同一次网页响应。
- 本地同步模型初始化、CPU 检索及磁盘保存无法强制中断；在它们完成后检查剩余预算。
  超时保留的草稿标为 `unverified`，失败记录包含错误码、阶段与可重试标记。
- 上传文件按会话隔离，采集审计每次单独保存；未配置密钥或 live 依赖时，界面会列出缺失项。
