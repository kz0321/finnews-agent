# FinNews Agent

基于多主题搜索、混合检索和大语言模型核验的金融新闻研究课程项目。
输入公司、截止日期、7/30 天窗口和研究重点，输出附原文证据的简报。

**支持 DeepSeek API，不需要 OpenAI key。** 本地演示无需任何密钥。
真实研究使用 Tavily 并行采集、CPU MiniLM 检索，以及同一个托管模型进行写作、核验和修订。

作者：Xu Kaizhi、Liu Hangxu、Zhang Yiqun、Fu Xuanyu、Guo Xinrui。

## 功能

- 输入中文或英文公司名，查询上市目录并选择对应市场，系统自动发现官网，无需手填代码和域名。
- 市场面板显示带币种和时间的最新可用价格、近六个月日收盘价与成交量，支持 CSV 下载。
- 分类资料库支持类型和全文关键词筛选，披露时间线将日期节点与原文、已核验结论关联。
- 财务全景使用 SEC 标准 XBRL。腾讯使用已核对的 2023–2025 财年官方年报快照，按研究截止日筛选。可播放历年营收同比、毛利率与经营现金流，点开对应申报。Apple 另有对齐期间的 Microsoft、Alphabet 对比。
- 收入/利润分组图、现金流对比与自由现金流形成图共享可下载的财务底表，每项保留原始字段、提交日期和财报链接。
- 时间线按披露日期展开全部节点，同日归组，以箭头标记时间方向，直接关联原文与已核验结论；不使用日期滑块隐藏事件。
- 深度研究先并行采集业绩、分部、展望和风险，评估覆盖后再对缺口补搜。港交所公告按股票代码或发行人身份校验。
- 四级来源体系：官方/监管、电话会与管理层材料、可信媒体、行业和竞争对手资料。
- PDF、HTML 和表格增强提取；失败页面进行本地二次读取，未知日期保留为待确认。
- BM25、MiniLM 与 RRF 混合检索；初始最多 20 个片段、单文档最多 4 个，并优先覆盖不同来源类型。
- 深度研究目标为至少 5 篇有效文档、3 个独立发布方、2 篇官方或监管资料；不足时自动补搜。
- SQLite 保存原文、日期、内容哈希、片段偏移、查询、状态转换和请求记录。
- Pydantic 结构化结论保留原文引用。无效引用只淘汰受影响的结论；通过核验的结论可回到原文。报告保留财报指标行及表头、期间和单位。
- 深度报告最多包含 12 条分类结论，并覆盖经营表现、驱动因素、展望、风险和资本配置。
- Streamlit 实时任务轨迹、档案和报告追问。相近日期、同公司、同主题及同窗口的深度研究可读取上次留下的缺口，调整首轮搜索。另提供批量 CLI、盲评导出和评分统计。
- MiniLM 进程内缓存、原文采集缓存和持久化向量缓存缩短重复任务耗时。
- B0：关键词草稿；B1：混合检索草稿；B2：混合检索与有界核验。

> 演示语料是自行编写的虚构数据，使用哈希向量和确定性抽取，只验证软件流程。
> 不能据此声称真实金融研究准确率或 MiniLM 的实验效果。实际验证范围见项目报告。

## 快速开始

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。

```bash
git clone https://github.com/kz0321/finnews-agent.git
cd finnews-agent
uv sync --frozen --extra dev
uv run finnews demo
uv run streamlit run app.py
```

打开 `http://localhost:8501`，选择“离线演示”，点击“开始研究”。
结果位于 `runtime/runs/<run-id>/`，包含简报、运行记录和原文片段。
不用 uv 时可在 Python 3.12 虚拟环境执行 `python -m pip install -e ".[dev]"`；
完整传递依赖锁定请使用 `uv.lock`。

联网模式输入公司名搜索后，选择交易所对应的公司即可开始。官网由搜索结果与模型识别，存在识别失败
的可能，失败时会说明原因而不会猜测股票代码。行情来自 Yahoo Finance 公共接口，可能延迟或被限流，
不是交易级实时数据。系统自动补充监管文件、电话会、可信媒体和行业资料。相同公司、截止日、窗口和研究
重点默认复用已采集原文；关闭“复用已采集资料”可强制重新联网。网页中的“研究档案”保存并展示
历史简报、来源等级、日期状态、证据和运行记录。

资料不足时默认保留显著标注的有限资料初稿，可关闭此选项强制执行完整门槛。
财务对比覆盖 SEC 标准 US-GAAP/IFRS 年度披露和腾讯官方年报快照。其他公司与字段的覆盖取决于可取得的原始披露。
按提交日期过滤历史截止日，不把季度、半年累计和年度混为一谈；同一行使用同一财报文件与币种。
缺失值留空，自由现金流只在经营现金流和固定资产现金购置支出齐备时计算；负值或零基期不显示同比。
结构化财务概览同时进入报告和本地档案，财报背景不受近期新闻窗口限制。旧档案可点击“补充 / 重试年度财务数据”。
SEC 原始数据缓存六小时；可选设置 SEC_USER_AGENT 为带真实联系方式的客户端标识，不需要新增 API 密钥。
披露时间线使用文献发布日期，不会把发布日期等同于事件发生日期。扫描 PDF、付费全文和目录未覆盖的公司不保证支持。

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

`.env` 已被 Git 忽略。DeepSeek 用于生成和核验；Tavily 用于并行搜索与复杂页面/PDF 提取。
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

项目使用 MIT 许可证，原始网页保留其权利。系统不执行交易或价格预测。
