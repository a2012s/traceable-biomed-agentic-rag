# Traceable Biomed Agentic RAG · 多智能体决策链与引用溯源

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-160%20passing-brightgreen.svg)](tests)

[![CI](https://github.com/a2012s/traceable-biomed-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/a2012s/traceable-biomed-agentic-rag/actions)

基于 **LangGraph** 的多智能体 Agentic RAG 参考实现：按数据域拆分的四个专职 agent 并行召回，
经跨域融合与 Critic 反思验收后生成**每条结论都可溯源**的回答。

> A domain-agnostic Agentic RAG skeleton: planning/reflection lives in the graph,
> domain knowledge lives in three replaceable modules (corpus, prompts, tools).
> 完整流程见 [docs/architecture.svg](docs/architecture.svg)。

![架构图](docs/architecture.svg)

> ⚠️ **数据声明**：内置语料为虚构教学数据，PMID / NCT 编号与真实记录无关，**禁止用于任何真实医疗决策**。
> 详见 [DISCLAIMER.md](DISCLAIMER.md)。

---

## 1. 快速开始

```bash
git clone <this-repo> && cd traceable-biomed-agentic-rag

# 无需 API Key：默认 Mock 规则引擎 + 本地 TF-IDF 向量 + 内存 Qdrant，离线跑通全流程
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[real-vector]"

python run.py "MS 的诊断标准是什么？"
python eval.py                      # 检索评估，秒级，不烧 token
python scripts/ab_eval.py           # 重排/切分/embedding/实体链接逐项 A/B（同一金标集）
python -m unittest discover -s tests -t .   # 160 项单元/行为测试
```

`pip` 同样可用：`pip install -e ".[real-vector]"`。

### 交互式 Web 演示

单页演示把运行时状态直接画出来：决策链时间线（并行 fan-out、反思回流）、跨域融合后的证据卡片、
回答内可点击并跳转到证据的引用高亮。

```bash
uv pip install -e ".[web]"
uvicorn web.server:app --host 127.0.0.1 --port 8765
# 浏览器打开 http://127.0.0.1:8765
```

后端默认强制 `LLM_PROVIDER=mock`——即使本机 `.env` 配了真实 key，演示页也不会触发付费调用；
只有显式设 `WEB_ALLOW_REAL_LLM=1` 才允许切真实模型。分享部署时页面会把 `sharecode` 透传到 API 请求。

## 2. 切到真实模型

```bash
cp .env.example .env
```

任选一家 OpenAI 兼容端点，填 key 即可（`LLM_PROVIDER` 决定用哪家）：

| 供应商 | `LLM_PROVIDER` | 需要填 |
|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` |
| 阿里云百炼 | `dashscope` | `DASHSCOPE_API_KEY` |

key 为空或 `LLM_PROVIDER=mock` 时自动降级到规则引擎，链路照常运行。

**延迟提示**：若主模型是推理型（如 `qwen4-max-preview`），把 `CHEAP_MODEL` 指向非推理模型
（如 `qwen-plus`）——查询重写走 cheap 档。实测重写节点从 134s 降到 12s，端到端从 265s 降到 30s。

## 3. 它到底解决了什么

通用 RAG 的问题不是"检索不到"，而是**错了也不知道**：单路检索漏召回、排序靠后、
检索到却不相关、生成时补脑。本项目针对每一环放一道工程约束：

| 环节 | 做法 | 消掉的问题 |
|---|---|---|
| Query Rewriting | UMLS 风格缩写消歧 + 多查询扩展 | "问法不对 → 检索跑偏"（MS = 多发性硬化/质谱） |
| 三路混合召回 | BM25 精确匹配 + Qdrant HNSW 向量 + KG 概念扩展，RRF 融合 | 单一召回漏检：药名/基因名靠 BM25，语义靠向量，概念靠图谱 |
| 跨域融合 | 按 `doc_id` 去重 → 按分数全局重排 → 丢弃低于最佳 50% 的片段 | 各域各自取 Top-k 后直接拼接，生成只看到单一数据域；通用词偶然命中会污染引用 |
| Critic 反思 | 高等级证据 ≥1、独立数据源 ≥2、命中实体 ≥2，否则回流重写（有轮次上限） | "证据不足仍强行生成" |
| 人工确认断点 | 机器本来还要再检索一轮时，图在 `human_review` 节点暂停并返回确认单；人工选继续 / 按补充说明再检索 / 中止后续跑 | "机制判断不了该不该继续，却只会两种反应：闷头烧钱，或武断拒答" |
| 引用校验 | 生成结果里的 citation 必须**同时**满足：doc_id 在证据集内 + quote 是证据原文子串 | 编造引用；以及更隐蔽的"引用真实文档但内容不支持结论" |
| 语料外拒答 | 打分只用「原问题 + 缩写展开」，不用重写后的通用词 | 重写器追加的 "systematic review" 让任何文档都"相关"→ 假 grounded |
| 父子上下文 | 命中片段回填**围绕命中句**的父文档窗口（非父文档开头） | 只给一句片段时"该剂量""上述试验"指代不明；截开头则长指南永远返回目录段 |

## 4. 实测数据（离线可复现）

56 条金标集（44 dev / 12 test），覆盖四种数据域、缩写消歧、跨域干扰、长指南细节、单文档必答。
相关度分三级（2 = 必需 / 1 = 佐证），因此除 Recall / MRR / Precision 外还能算 **nDCG@5** 与
**必需证据召回率**——二值相关度下"把必需证据排第 1"和"排第 5"得分相同，nDCG 才能区分。

下表每行只改一个变量，同一金标集、同一 embedding。复现：`python scripts/ab_eval.py`

| 配置 | Recall@5 | MRR | nDCG@5 | 必需召回 | P@5 | ms/题 |
|---|---|---|---|---|---|---|
| RRF 直出（不重排） | 0.790 | 0.693 | 0.638 | 0.830 | 0.397 | 0.4 |
| **+ 内置重排（默认）** | **0.818** | **0.797** | **0.749** | **0.893** | 0.412 | 1.0 |
| + 切分 320 | 0.802 | 0.803 | 0.738 | 0.857 | 0.403 | 1.5 |
| hash 向量替代 tfidf | 0.524 | 0.521 | 0.448 | 0.637 | 0.200 | 0.9 |
| 关闭实体链接 | 0.827 | 0.807 | 0.758 | 0.911 | 0.415 | 1.0 |

端到端（`LLM_PROVIDER=mock python eval.py --full`）：Recall 0.821 / MRR 0.783 / nDCG 0.733 /
引用准确率 0.454 / 引用支持率 0.964 / 干扰泄漏 0.304 / 证据充分率 0.839。

这张表最值得讲的不是"默认配置最好"，而是**每一项改动都被指标证伪过**：

1. **重排是唯一大幅正收益的环节**：MRR 0.693 → 0.797，nDCG 0.638 → 0.749。
   但代价是延迟从 0.4ms 涨到 1.0ms/题——这还只是 IDF 加权余弦，
   换成真 cross-encoder 后延迟会到几十毫秒级，那才是真实的取舍点。

2. **切分在本语料上不划算，默认关闭**。Recall 0.818 → 0.802，nDCG 0.749 → 0.738。
   机制上可解释：TF-IDF 的相似度由"查询词是否出现"决定，长文档不存在稠密向量那种
   "主题被平均稀释"的问题，切分没有收益可拿；反而小块会放大通用词碰撞——
   影像报告里的 `No mass effect` 会被 `mass spectrometry` 召回进前 5，把质谱问题误判成证据充分。
   实现完整保留（`CHUNK_SIZE=320` 一键开启），并配了父子回填：
   命中 300 字小块后，把**围绕命中句的父文档窗口**（不是父文档开头——长指南开头永远是目录段）
   交给生成节点。换成 `EMBEDDING_BACKEND=api` 后应重测，稠密向量下切分通常显著为正。

3. **hash 向量差一半**（nDCG 0.448 vs 0.749）。"离线可跑"和"能用"是两件事：
   crc32 投影没有语义，同义词查询直接 miss。默认 tfidf 是离线可用的下限，不是上限。

4. **实体链接全局看是负收益，但在它针对的故障模式上有效**。全局 Recall 0.818 → 0.827（关闭后更好），
   差异在噪声内。但把范围收窄到同形词碰撞的 6 个问题：
   **跨义项串味率 0.233 → 0.088**（关闭时 43 条证据里 10 条来自另一义项，开启时 34 条里 3 条）。
   代价是降权会让部分**正确**文档跌破融合阈值，证据条数从 8 降到 5，多文档问题的召回因此受损。
   "少引用错文档"换"少召回对文档"——这个取舍是主动的，不是意外。

> 小样本提醒：n=56 的 95% bootstrap 区间仍在 ±0.09 量级，上表里 0.01 级别的差异
> 不能当信号读。分层报告也印证：dev 44 条 Recall 0.830 / test 12 条 0.778。
> 这些数字用于**回归对比**（改动前后是否退化），不是对外宣称的生产精度。

LLM 自主工具选择（默认开，`TOOL_USE_ENABLED=0` 可关）让工具返回的文档经同一 reranker
打分后进入证据链；`python eval.py --full` 可对比开关前后的端到端指标。

### 4.1 生成侧：该拒的有没有拒，答案有没有超出证据

检索指标只回答"证据找得对不对"。RAG 真正翻车的地方在生成侧，而且是两种**相反**的翻车：

- **该拒的没拒**（假 grounded）：语料外的问题硬编一个答案。答错会被发现，假 grounded 看起来有据可依。
- **该答的超出证据**：引用全都合规，但结论没被证据撑住——quote 校验只能证明"引的那句出自这篇文档"，
  证不了"这句和结论是一回事"，更证不了"没有漏掉的第二段结论"。

为此加了两套**确定性**指标（`src/eval/negative_set.py`、`src/eval/faithfulness.py`）。

**负样本与拒答**（20 条语料外问题，分 unrelated / adjacent / edge 三档，逐条可查 `negative_cases.jsonl`）：

| 指标 | mock | 真实模型 |
|---|---|---|
| 拒答率 | 1.000 | 1.000 |
| 干净拒答率（拒答且没硬凑证据） | 0.850 | 0.850 |
| 带噪音拒答率 | 0.150 | 0.150 |
| 假 grounded 条数 | 0 | 0 |
| 拒答召回率 / 精确率 | 1.000 / 0.690 | 1.000 / 0.690 |
| 过拒率（语料内却拒答） | 0.161 | 0.161 |

> 两列完全相同不是巧合：**拒答由证据充分性门控决定，发生在生成模型之前**，
> 两次评测共用同一检索后端——这说明拒答行为是管线属性而非 LLM 属性。
> 换检索配置（rerank、k、语料）时这一列才会变。

混淆矩阵 TP=20（正确拒答）/ FP=9（过拒）/ FN=0（假 grounded）/ TN=47。
四个数必须一起看：假 grounded 会拉低拒答召回率，但**精确率可能依然很高**，
只报一个指标就会漏掉最危险的失败。过拒（FP）也不一定是 bug——有些题确实证据不足，
报告里逐条列出供人工判断，而不是当成错误率扣分。

**逐句忠实度**：答案按句切成结论段，每段挂自己的引用标签，再逐段核验
（真实模型列为 qwen-max 全量跑 56 条，按最终口径离线重算，复现：`python scripts/recompute_faithfulness.py eval_runs/20261202T101129Z`）：

| 指标 | mock | 真实模型 |
|---|---|---|
| 结论段带出处率 `citation_coverage` | 1.000 | 0.864 |
| 可核验率（占带出处段） | 1.000 | 0.882 |
| 忠实度（可核验段中被证据撑住的比例） | 1.000 | 0.873 |
| 不含数字闸的宽松口径 | 1.000 | 0.943 |
| 平均术语覆盖率 / 数字保真度 | 1.000 / 1.000 | 0.925 / 0.971 |

> **mock 这一列的忠实度数字是平凡值**：mock 答案就是证据原文拼装的，
> 引用合规与结论覆盖必然全中，1.000 只证明评测链路通，不证明质量。
> 有效测量看真实模型那一列。

口径上有五个坑值得单独说（实现细节与理由见 `src/eval/faithfulness.py` 模块文档，逐条行为锁定在 `tests/test_faithfulness.py`）：

1. **只核验跨语言可比的内容**。语料是英文摘要、真实模型答中文，
   全词覆盖率在真实模型上恒在 0.1 上下——测的是语言差，不是幻觉。
   所以只核验数字与拉丁实词（L858R / osimertinib / OS），中文实词排除在分母外，
   并单独计成"不可核验"，让读者知道分母有多小。
2. **数字走独立硬闸**。"38.6" 与 "88.8" 在词覆盖率里只差 0.2，
   但医学问答里数字就是结论本身。允许的唯一误差是证据值四舍五入到结论的精度
   （38.6→39 算命中，38.6→88.8 不算）。
3. **缩写与排版噪声不算证据**。全大写缩写（NMOSD / DMT / OS）不参与覆盖率——
   证据写全称、结论写缩写是常态，拿形态差异判负是误伤；
   列表序号 "1)"、证据等级 "1 级"、被否定作用域里的数字（"未提供 95% CI"）同样先剥掉。
4. **中文句号后没有空格也要能切句**。真实模型的 56 条答案里 53 条是
   "……[NCT04925583]。因此……"的融合句——切不开的话，多个结论融进一段，
   且融合段里只要出现一个"未提供"，整段（含真实结论）都会被缺口说明规则豁免出
   数字闸。全角句末标点不参与小数，无条件切是安全的；ASCII 句号必须要求
   后跟空白，否则 38.6 会被切成半截。
5. **证据缺口说明不进任何分母**。"证据未提供 95% CI"是在如实报告证据边界，
   不是从证据里取出的结论，对"证据没说什么"本来就给不出引用。实测真实输出
   109 条无出处段里 47% 是这类——不分类的话，诚实反而要被 citation_coverage 扣分。

> 这些规则不是拍脑袋定的，是拿真实模型的输出逐条撞出来的——
> 每条规则在 `tests/test_faithfulness.py` 里都有锁定其行为的测试，
> 触发它的真实输出形态写在测试与模块文档的注释里。
> 指标口径改了不必重跑模型：逐样本明细落盘了答案与证据原文，
> `python scripts/recompute_faithfulness.py` 可离线重算。
> 上表真实列就是重算的产物，口径修正走了三步：
> 融合句口径（带出处率 0.852）→ 只修切句（0.791，融合段拆开后每句都要自己挂出处）→
> 再豁免缺口说明（0.864，诚实报告证据边界不再被扣分）。
> 可核验率同步从 0.676 回到 0.882；忠实度本身（0.873）三步不变——
> 说明它对切句与分母修正都不敏感，这个数是稳的。

## 5. 代码结构

```
src/
├─ agents/
│  ├─ graph.py        状态机：条件边、并行 fan-out / fan-in 汇聚、反思回流、HITL 断点、checkpointer
│  ├─ nodes.py        编排 / 重写 / 工具选择 / 四域 agent（工厂）/ 融合 / 反思 / 人工确认 / 拒答 / 生成
│  ├─ prompts.py      提示词集中管理，便于迭代与评估
│  └─ tool_params.py  工具入参抽取：查询 ∩ 语料词表，不硬编码领域名词
├─ rag/
│  ├─ retriever.py    BM25 + 向量 + KG 三路召回，RRF 融合；父文档表与窗口回填
│  ├─ reranker.py     IDF 加权余弦打分（cross-encoder 占位）+ 跨域融合 + 证据窗口
│  ├─ chunking.py     句界感知切分 + 父子检索（默认关，见 §4 消融）
│  ├─ embedding.py    可插拔 Embedding：hash / tfidf / api（真模型）
│  └─ vector_store.py Qdrant 本地 HNSW + numpy 兜底，同一接口
├─ tools/biomedical.py  ToolSpec 单注册表：Pydantic 校验、异步、错误二分、MCP schema 导出
├─ eval/
│  ├─ golden_set.py    56 条分级金标（44 dev / 12 test）
│  ├─ negative_set.py  20 条语料外负样本（unrelated / adjacent / edge 三档）
│  ├─ faithfulness.py  逐句忠实度：结论切分 + 数字硬闸 + 术语覆盖
│  ├─ metrics.py       检索/生成/拒答指标（nDCG、混淆矩阵、bootstrap CI）
│  └─ runner.py        评估运行器：逐样本 jsonl + 汇总报告
├─ deps.py             懒加载依赖容器（import 不触发建索引）
├─ state.py            共享状态与 reducer（去重累积 / 累加计量）
└─ llm.py              真实/Mock 双模式、分层路由、指数退避、真实 token 计量

scripts/
├─ ab_eval.py          一条命令跑检索链路 A/B：重排/切分/embedding/实体链接逐项对比
├─ recompute_faithfulness.py  按落盘的答案与证据离线重算忠实度（口径迭代不再重跑模型）
└─ pre-commit          提交前拦截 .env 的钩子

web/
├─ server.py           FastAPI：/api/ask（含 interrupted 契约）、/api/ask/resume、SSE、metrics
└─ index.html          单页演示：决策链、证据卡片、引用高亮、人工确认面板
```

## 6. 设计决策与依据

| 决策 | 做法 | 为什么 |
|---|---|---|
| 按数据域拆 agent，而非按功能 | literature / clinical / report / kg 各自持有数据源与专属工具 | 数据域异构且权限边界不同；按域拆才能并行召回、独立扩缩容、分别评估 |
| 状态机而非 prompt chain | `StateGraph` + 条件边 + `MemorySaver` | 反思是有环图，需要显式迭代上限与断点续跑；对话式链路表达不了回退 |
| 召回与打分分离 | 重写后的查询只用于**召回**，打分用「原问题 + 缩写展开」 | 重写为了放宽召回必然引入通用词，用它打分会让无关主题"被覆盖" |
| 证据去重累积而非重置 | reducer 按 `doc_id` 合并，保留高分项 | 早期"反思即清空"的实现让反思一轮就把上一轮有效证据全丢了，多跑一轮反而更差 |
| 多义缩写按语境选义项 | 线索词表判定（诊断/影像 → 疾病义；定量/色谱 → 方法义），无线索才保留全部 | 无脑扩展全部义项，问"诊断标准"会把质谱方法学论文召回并引用 |
| 融合后按相对分截断 | 低于最佳证据 50% 的丢弃 | 单个通用词偶然命中（`mass effect` 撞 `mass spectrometry`）会污染引用；绝对阈值跨查询不可比 |
| 切分默认关，但实现完整 | `CHUNK_SIZE=0`；开启后小块检索、父窗口回填 | 本语料实测切分不划算（nDCG -0.011）且放大通用词碰撞。与其"实现了就开着"，不如把开关和实测数字一起交出来 |
| 父窗口围绕命中句，不截父文档开头 | `parent_context()` 先定位命中句再取 700 字窗口 | 长指南开头永远是"Scope and definitions"；截开头等于回填 700 字目录 |
| 引用要 quote 子串校验，不只看 doc_id | `{"doc_id","quote"}`，归一化后必须是证据原文子串 | ID 合法只证明"这篇文档在证据里"，不证明"这句话出自这篇文档" |
| 证据去重键带 source | `(source, doc_id)` | 同一个 PMID 可能同时进文献库与内部报告库，只用 doc_id 会把后者误判为重复丢掉 |
| 依赖懒加载 | `deps.py` 用 `lru_cache` | 模块顶层建索引会让 `import` 付出全量代价，也让测试无法注入替身 |
| 错误二分 | 超时/429 → 指数退避重试；参数非法/未知工具 → 立即失败 | 前者状态可恢复，重试有意义；后者重试只会放大成本 |
| 单注册表 | `ToolSpec(name, schema, handler, description)` | 早期 handler 与 schema 分两处维护，加工具必忘一处；现在还能直接导出 MCP schema |
| LLM 自主工具选择 | `tool_use` 节点与 query_rewriter 并行，模型看 schema 选工具，结果进证据链 | 固定工具映射只是 trace 装饰；实测自主选择让默认档 Precision +0.014、引用准确率 +0.014 |
| 多轮只传文本不传状态 | `history` 只把 Q/A 文本送进 query_rewriter 做指代消解，不复用 thread 内部状态 | 复用状态会让上一轮的 evidences/reflection_count 泄漏到新问题，出现"越聊越离谱" |
| HITL 用图内断点而非外部队列 | `interrupt()` 停在 `human_review` 节点，`Command(resume=...)` 从该点续跑 | 断点状态由 checkpointer 保存，人工决定后不必重跑前面的检索与反思；外部队列得自己维护中间态 |
| HITL 默认关 | `HITL_ENABLED=0`，只有 Web 演示显式开启 | `eval.py` 与批处理无人值守，中断会让进程停在等人这一步——默认开等于把离线评测挂死 |
| 评测留出 holdout | 56 条切成 44 dev / 12 test，test 不参与调参；落逐样本 jsonl 与 bootstrap CI | 同一批样本既调参又报告会有乐观偏差；分层报告实测 dev Recall 0.830 vs test 0.778 |
| 相关度分三级 | 2 = 必需 / 1 = 佐证；指标同时给 Recall 与 nDCG | 二值相关度下"排第 1"与"排第 5"同分，重排的价值量不出来 |
| 拒答看混淆矩阵，不看单一比例 | TP/FP/FN/TN 四个数 + 假 grounded 逐条列出 | 假 grounded 拉低召回率却可能不拉低精确率，只报一个会漏掉最危险的失败；过拒不一定是 bug |
| 忠实度只核验跨语言可比的内容 | 数字 + 拉丁实词；中文实词仅在证据同为中文时核验，否则排除在分母外并计为"不可核验" | 中文答案 × 英文证据下全词覆盖率恒在 0.1 上下，测的是语言差不是幻觉 |
| 数字走独立硬闸，容差只给四舍五入 | 结论里每个数字都必须能在被引证据中找到；证据值四舍五入到结论精度后相等即算命中 | 词覆盖率对数字几乎无分辨力（38.6 vs 88.8 只差 0.2），而医学结论的载荷就是数字 |
| 忠实度用确定性规则，不用 LLM judge | 句界切分 + 标签位置规则 + 数字闸 + 术语覆盖 | LLM judge 不可复现、每次跑会漂、要额外花钱；本项目要的是"改动前后差异可信" |
| 忠实度分母只算可核验的结论段 | 挂引用但没有可比内容的段单独计为"不可核验"，不进分母 | 把核不了的段算作"不支撑"是把度量缺口当模型缺陷；算作"支撑"是白送分 |
| 测试强制离线 | `tests/__init__.py` 里设 `LLM_PROVIDER=mock` | 否则本地跑测试会打到 `.env` 里的付费 API（真实踩过） |

## 7. 哪些是真的，哪些是模拟的

诚实标注比"看起来完整"更重要——真实边界写清楚，使用者才能正确评估能不能用：

| 模块 | 状态 |
|---|---|
| LangGraph 编排、条件边、反思回流、状态 reducer | ✅ 真实实现 |
| 三路召回 + RRF + 重排 + 证据窗口 | ✅ 真实算法（重排是特征打分，非神经网络） |
| 切分与父子检索 | ✅ 真实实现（默认关，理由与实测见 §4） |
| 引用 quote 子串校验 | ✅ 真实实现；真实模型实测 4/4、4/5 通过，未通过的多为改写而非编造 |
| 逐句忠实度 | ✅ 确定性规则实现；只核验跨语言可比内容，跨语言语义蕴含核不了（见 §4.1 与 §9） |
| 拒答混淆矩阵 | ✅ 确定性实现，20 条人工负样本；分布与真实用户提问不同，指标只在本语料口径内成立 |
| Qdrant 本地 HNSW / numpy 兜底 / 维度变更重建 | ✅ 真实实现 |
| TF-IDF Embedding | ✅ 真实计算（离线可跑，非语义模型） |
| hash Embedding | ⚠️ 降级兜底，语义能力弱；实测 nDCG 0.448 vs tfidf 0.749。用 crc32 投影，跨进程可复现 |
| Cross-Encoder 重排 | ⚠️ 用 IDF 加权余弦 + 先验模拟，`score()` 换成 bge-reranker 即可；外部端点支持 generic/siliconflow/dashscope 三种协议 |
| 四个生物医学工具 | ⚠️ 本地语料模拟，`pubmed_search` 等替换为真实 API 即可 |
| LLM 工具选择 | ✅ 真实调用链（模型输出 → Pydantic 校验 → dispatch → reranker → 证据）；mock 模式用领域规则模拟 |
| 多轮指代消解 | ⚠️ 上下文传递与缓存隔离是真实的；mock 模式用词表反查做启发式消解，真实模型用 prompt 完成 |
| 人工确认断点 | ✅ LangGraph `interrupt` + `Command(resume)` 真实暂停/续跑，三种决定各走独立出口；断点存活范围受 checkpointer 限制 |
| 95% 置信区间 | ✅ bootstrap 重采样实现；但 n=12 区间很宽，只标注不确定性，不构成显著性结论 |
| Critic | ⚠️ 规则判定（可解释、零成本），非 LLM judge |
| 语料 | ⚠️ 虚构教学数据，编号与真实记录无关 |

生产化只改三处：`build_index()` → 真实数据源、`EMBEDDING_BACKEND=api` → 领域 embedding、
`CrossEncoderReranker.score()` → 真实重排模型。编排层不用动。

## 7.5 生产化增量

以下能力都**默认关闭或退化为原行为**，开箱即用的离线 Demo 不受影响；配置项见 `.env.example`。

| 能力 | 开关 | 实现与依据 |
|---|---|---|
| 持久化检查点 | `CHECKPOINTER=sqlite` + `uv pip install -e ".[production]"` | 换掉 `MemorySaver`，重启/多 worker 可按 thread_id 续跑；缺依赖自动降级内存并告警 |
| 并发与超时 | `MAX_CONCURRENCY` / `REQUEST_TIMEOUT_S` | Web 层 `Semaphore` + `wait_for`，避免多请求打满检索线程 |
| 可观测性 | 默认开 | `X-Request-ID` 贯穿响应头与响应体；`/api/metrics` 给出请求数、错误数、P50/P95/P99、缓存命中率 |
| 答案缓存 | `ANSWER_CACHE_TTL_S` | 键含语料版本摘要、embedding/检索配置、模型档位；换配置不会吃到旧答案 |
| 实体链接 | `ENTITY_LINKING=1` | `eGFR`（肾功能）与 `EGFR`（基因）同形异义，对另一义项证据降权而非硬删；碰撞子集串味率 0.233 → 0.088，代价是多文档问题召回略降（见 §4 第 4 条） |
| 外部重排 | `RERANKER_API_URL` | 批量 POST `{query, texts}` → `{scores}`，接真 cross-encoder（单条 `{query, text}` 端点仍兼容）；失败熔断降级内置打分 |
| 流式接口 | 默认开 | `POST /api/ask/stream` SSE；当前推送粒度为整条链路完成，token 级需改 generate 节点 |
| 反馈闭环 | `FEEDBACK_ENABLED=1` | `/api/feedback` + `/api/feedback/summary`，SQLite 事务写入，**只存问题哈希不存原文** |
| 检索鲁棒性 | `FUSE_MIN_KEEP` / `RRF_K` / `RERANK_CANDIDATES` | 融合保底防止"最佳项离群→只剩 1 条→必然拒答"；RRF 先过滤再排名，单域检索不再被摊薄；重排只取前 N 条候选 |
| 成本闸门 | `MAX_TOKENS_PER_REQUEST` | 反思除轮次上限外，再加 token 预算与"本轮零新增证据"早停，避免枯竭查询空转 |
| 外部重排熔断 | `RERANKER_TIMEOUT_S` / `RERANKER_BREAKER_COOLDOWN_S` | 批量请求（不再逐文档发 HTTP）+ 实例级熔断，失败不改写全局配置 |
| 人工确认断点 | `HITL_ENABLED=1` | Critic 判不足且机器本来还要再检索时，`POST /api/ask` 返回 `interrupted=true` + 确认单，`POST /api/ask/resume` 带 `thread_id` + 决定续跑（见下方代码块） |

HITL 的三种决定：`approve` 带不确定性继续生成（证据不变，`grounded` 仍为 false）；
`refine` 把人工补充说明拼进 `query_focus` 再检索一轮（计入反思轮次，不能靠反复点绕过 `MAX_REFLECTIONS`）；
`abort` 走独立 `refuse` 节点直接拒答，**不调用生成模型**。

```bash
# 1) 中断：Critic 判证据不足，图停在 human_review
curl -s localhost:8765/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"mass spectrometry 质谱分析在血清蛋白定量中的应用"}'
# → {"interrupted": true, "thread_id": "web-…", "review": {"critique": "…", "options": [...] }}

# 2) 续跑：三种决定之一，可带补充说明
curl -s localhost:8765/api/ask/resume -H 'Content-Type: application/json' \
  -d '{"thread_id":"web-…","decision":"refine","note":"只看血清蛋白定量"}'
# → {"interrupted": false, "review_decision": "refine", "reflection_count": 1, "answer": "…"}
```

已完成的 thread 再调 resume 返回 409（不会悄悄重跑一遍重复计费），`decision` 非法返回 422。

实测：`python -m unittest discover -s tests -t .` 160 项通过；`python eval.py` 与 `python eval.py --full` 指标未退化。

仍属 Demo 范畴、没有假装完成的部分：真实语料与版本过滤、token 级流式、多实例共享检查点/指标/反馈（当前是进程内）、
速率限制与鉴权（当前只有并发上限）。这些需要外部资源，代码留了接口但没有虚构实现。

## 8. 领域迁移

领域绑定只有三处：`src/data/corpus.py`（数据源与切分）、`src/agents/prompts.py`（术语与证据判据）、
`src/tools/biomedical.py`（外部工具）。状态机、反思、融合、引用校验、错误二分、token 计量全部领域无关。

换成代码库问答（如 AOSP 定制）需要额外补三件事，本项目没有假装支持：
AST 级切分（tree-sitter，别按字符切坏函数）、符号索引与调用图（LSP/ctags 补调用链）、
版本维度进状态（证据带 branch/tag，Critic 过滤跨版本证据）。

## 9. 已知限制

- 语料仅 27 篇文档（含 2 篇长指南），检索指标仍偏乐观；`retrieve_top_k=50` 大于语料规模，等于不做候选过滤，重排看到的是全量——换成真实语料后这个参数才有筛选意义
- TF-IDF 不懂语义，"同义词但不同词"的查询召回不到，需切 `EMBEDDING_BACKEND=api`
- 反思判据是规则而非 LLM judge，复杂证据冲突场景判不准
- Mock 模式的编排器/重写器是规则引擎，只能覆盖样例问题涉及的表述
- 流式输出只做到整条链路完成推一帧，不是 token 级；并发上限是进程内 `Semaphore`，
  多 worker 不共享；结果缓存是进程内 TTL，多实例不共享
- 词形碰撞已加实体链接降权（碰撞子集串味率 0.233 → 0.088），但仍是规则判据而非 UMLS 实体链接；
  `eGFR`（肾功能）与 `EGFR`（基因）在更复杂语境下仍可能残留同形误召回
- 人工确认的断点存在 checkpointer 里：`CHECKPOINTER=memory`（默认）时进程重启即丢失、多 worker 也不共享，
  生产要配 `sqlite`/Redis 才能让人工确认跨重启存活
- 开启 `HITL_ENABLED=1` 时不读也不写答案缓存（否则命中缓存会整段跳过图，确认环节永远不触发），
  等价于每次请求都完整跑一遍，延迟与成本按未命中计
- Reranker 是 IDF 加权余弦模拟，不是真 cross-encoder；语义改写型查询仍需 `EMBEDDING_BACKEND=api`
- 逐句忠实度只核验**跨语言可比**的内容（数字、拉丁实词）。中文结论的语义部分
  （"可延长生存期"这类既无数字也无英文实词的判断）无法表层核验，会被计入"不可核验"而不进分母；
  要覆盖这一层需要 NLI 模型或 LLM judge，本项目刻意不做（不可复现）
- 忠实度的数字闸对**算术推导**偏严：模型若由 HR 0.86 推出"风险降低 14%"，推导值不在证据里 →
  判为不支撑。方向是"偏严"，报告里同时给出不含数字闸的宽松口径，两者之差即敏感度
- 负样本集是人工构造的 20 条，难度分三档但分布与真实用户提问不同；
  拒答率 1.000 只说明"在这 20 条上没有假 grounded"，不能外推成系统的整体拒答能力

## 10. 五个核心设计要点

1. **多 agent 不是目的**：Agentic 的"agentic"指检索决策进入可反思闭环，与 agent 数量无关。
   这里拆多 agent 的理由是数据域异构 + 工具权限边界，不是"看起来高级"。
2. **有环图必须用状态机**：反思回退、迭代上限、断点续跑，prompt chain 表达不了。
3. **召回与打分必须分离**：这是"假 grounded"的根因——重写放宽了召回，却同时污染了相关性判断。
4. **指标要能证伪自己**：第 4 节每行只改一个变量，默认配置是测出来的取舍，不是拍脑袋定的。
   至今有**五条**假设被指标推翻并如实回写：切分默认关闭、实体链接的收益收窄到碰撞子集、
   父文档回填从"截开头"改为"围绕命中句"、"词覆盖率能测忠实度"（实际测的是语言差）、
   "引用通过 quote 校验 = 答案忠实"（引用合规证不了结论被支撑）。
   **能被自己的数据推翻，比数字好看更重要。**

   更进一步：忠实度指标本身也是被真实输出撞出来的。拿真实模型的答案逐段核验，
   暴露了四类"假幻觉"——列表序号当数字、缩写形态当术语不匹配、被否定的数字当数值幻觉——
   逐个修掉之后指标才敢拿去下结论（每条修法在 `tests/test_faithfulness.py` 里有锁定测试）。
   **指标也有校准过程，而且必须写出来。**
5. **诚实标注缺口**：哪些是模拟实现、哪些没做（真实语料、token 级流式、AST 切分），
   比声称"全都能做"更可信。

## 11. 演示问题（都实测过）

| 问题 | 会看到什么 |
|---|---|
| `EGFR 突变非小细胞肺癌的一线治疗方案是什么？` | 文献 + 临床试验 + 图谱三域同时命中，一次通过验收；报告域证据因相关度不足被融合阶段裁掉（`VERBOSE=1` 可看到裁剪前后的候选数） |
| `MS 的诊断标准是什么？` | 缩写消歧方向正确：只展开 multiple sclerosis，不把质谱方法学论文带进引用 |
| `mass spectrometry 质谱分析在血清蛋白定量中的应用` | 证据等级不足 → 反思一轮后因「本轮零新增证据」早停（不跑满上限）→ 如实标注"证据不足" |
| `CRISPR base editing 在镰状细胞病中的长期安全性如何？` | 语料外问题：evidence 为空、`grounded=False`；证据为 0 直接早停，不空转反思 |
| `mass spectrometry 质谱分析在血清蛋白定量中的应用`（加 `HITL_ENABLED=1`） | Critic 判证据不足 → 图暂停并弹出确认单；选「再检索」带回补充说明多跑一轮，选「中止」不调用生成模型直接拒答 |

```bash
VERBOSE=1 python run.py "mass spectrometry 质谱分析在血清蛋白定量中的应用"   # 看实时决策链
HITL_ENABLED=1 uvicorn web.server:app --port 8765                          # 打开人工确认面板
```

> 语料外（CRISPR）那条不会弹确认：证据为 0 说明检索已枯竭，再问人只是噪音，图会直接走到拒答。

## 12. 开源与协作

- 许可证：MIT（见 [LICENSE](LICENSE)）
- 数据与免责：[DISCLAIMER.md](DISCLAIMER.md)
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- English version: [README_EN.md](README_EN.md)
- 提交前先装密钥拦截钩子（防止误提交 `.env`）：
  ```bash
  cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
  ```
