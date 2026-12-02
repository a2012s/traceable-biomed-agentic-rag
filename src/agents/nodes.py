"""LangGraph 节点实现：编排、查询重写、四个数据域专家、反思验收、生成。

依赖通过 `deps` 懒加载获取，不在导入期构建索引——详见 src/deps.py。
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable

from langgraph.types import interrupt

from ..config import get_settings
from ..deps import get_llm, get_reranker, get_retriever
from ..llm import parse_json_loose
from ..logging_setup import TRACE_LOGGER
from ..state import AgentState, Evidence, TraceEntry
from ..tools.biomedical import TOOL_SPECS, dispatch
from ..utils.text import content_tokens
from . import tool_params
from .prompts import (
    ANSWER_SYSTEM,
    ORCHESTRATE_SYSTEM,
    REWRITE_SYSTEM,
    REWRITE_WITH_HISTORY_HINT,
    TOOL_SELECT_SYSTEM,
)

settings = get_settings()
logger = logging.getLogger(__name__)
trace_logger = logging.getLogger(TRACE_LOGGER)

# 单一来源：编排器白名单与图节点注册共用，避免两处各写一份名单
AGENT_NAMES: tuple[str, ...] = ("literature", "clinical", "report", "kg")


def _trace(agent: str, action: str, detail: str, start: float, tokens: int = 0) -> TraceEntry:
    return TraceEntry(
        agent=agent,
        action=action,
        detail=detail,
        elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        tokens=tokens,
    )


def _verbose(entry: TraceEntry) -> None:
    trace_logger.debug(
        "[%s] %s: %s (%sms, %s tok)",
        entry["agent"], entry["action"], entry["detail"],
        entry["elapsed_ms"], entry["tokens"],
    )


async def orchestrator(state: AgentState) -> dict:
    start = time.perf_counter()
    # to_thread：invoke 内部是同步 HTTP，直接调用会阻塞整个事件循环，
    # Web 层的 Semaphore 限并发随之退化为 1（多请求排队等一个同步调用）
    raw = await asyncio.to_thread(
        get_llm().invoke,
        ORCHESTRATE_SYSTEM, state["question"], mock_key=f"orchestrate|{state['question']}",
    )
    result = parse_json_loose(raw.content)
    agents = [a for a in result.get("agents", []) if a in AGENT_NAMES] or ["literature", "kg"]
    plan = result.get("plan", "")[:200]
    entry = _trace("orchestrator", "plan", plan, start, raw.tokens)
    _verbose(entry)
    return {
        "domain": str(result.get("domain", "general"))[:80],
        "dispatch": agents,
        "plan": plan,
        "evidences": [],   # 用 reducer 初始化，占位不影响归并
        "traces": [entry],
        "token_usage": {"orchestrator": raw.tokens},
        "reflection_count": 0,
        "query_focus": "",
    }


async def query_rewriter(state: AgentState) -> dict:
    start = time.perf_counter()
    focus_hint = f"\n上一轮反思意见：{state.get('query_focus', '')}" if state.get("query_focus") else ""
    # 多轮对话：把最近几轮 Q/A 作为指代消解上下文。
    # 只送问题文本、不送上一轮证据全文——后者会把旧答案的引用带进新问题的检索，
    # 造成「上一轮的证据污染下一轮」的隐性串联。
    history = (state.get("history") or [])[-3:]
    history_hint = ""
    if history:
        lines = [f"Q: {h.get('question', '')[:160]}  A: {h.get('answer', '')[:160]}" for h in history]
        history_hint = REWRITE_WITH_HISTORY_HINT.format(history="\n".join(lines))
    user_input = state["question"] + focus_hint + history_hint
    # 重写属于抽取类任务，路由到便宜模型；未配置 cheap_model 时自动复用主模型
    result, raw = await asyncio.to_thread(
        get_llm().json_invoke,
        REWRITE_SYSTEM,
        user_input,
        # mock_key 必须包含历史摘要：mock 的规则引擎靠 key 还原输入，
        # 只传原问题会让指代消解在 mock 模式下完全失效（真实模型走 user_input 不受影响）。
        mock_key=f"rewrite|{user_input}",
        tier="cheap",
        return_meta=True,
    )
    queries = (result.get("rewritten_queries") or [state["question"]])[:5]
    abbrs = result.get("abbreviations_resolved", [])[:5]
    focus = str(result.get("query_focus", ""))[:200]
    entry = _trace(
        "query_rewriter", "rewrite",
        f"生成 {len(queries)} 条查询；消歧 {abbrs[:3]}",
        start, raw.tokens,
    )
    _verbose(entry)
    return {
        "rewritten_queries": queries,
        "query_focus": focus,
        "traces": [entry],
        "token_usage": {"query_rewriter": raw.tokens},
    }


def _tool_catalog() -> str:
    """把注册表投影成 LLM 可读的工具清单（name + description + JSON Schema）。

    从 TOOL_SPECS 实时生成而非手写字符串：新增工具时提示词自动跟上，
    不会出现「加了工具但模型不知道」的两处维护问题。
    """
    lines = []
    for spec in TOOL_SPECS:
        schema = spec.schema.model_json_schema()
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        args = ", ".join(
            f"{k}:{v.get('type', 'any')}{'*' if k in required else '?'}" for k, v in props.items()
        )
        lines.append(f"- {spec.name}({args}): {spec.description}")
    return "\n".join(lines)


def _normalize_tool_hits(result: object) -> list[dict]:
    """把各工具异构返回统一成文档字典列表。

    pubmed/report 返回 list[dict]；umls_expand 返回 {"kg_docs": [...]}。
    这里做归一化，让证据转换逻辑不必知道每个工具的内部结构。
    """
    if isinstance(result, list):
        return [r for r in result if isinstance(r, dict) and "doc_id" in r]
    if isinstance(result, dict):
        docs = result.get("kg_docs") or result.get("docs") or []
        return [r for r in docs if isinstance(r, dict) and "doc_id" in r]
    return []


async def tool_use(state: AgentState) -> dict:
    """LLM 自主工具选择节点：模型看 schema 决定调什么、传什么参数。

    与四个「固定工具」的域 agent 互补：域 agent 保证每个数据源都被检索到（召回底线），
    本节点让模型按问题语义额外调用工具，取其返回文档作为补充证据。
    两者结果都进 candidates，由 fuse 统一去重融合。

    关键工程点：
    - 模型输出的参数必须过 Pydantic（dispatch 内校验），幻觉参数被拒绝而不是打到下游；
    - 单个工具失败只降级该工具，不中断主流程；
    - mock 模式用领域规则模拟选择，保证离线也能演示完整 tool-use 闭环。
    """
    if not get_settings().tool_use_enabled:
        return {"tool_docs": [], "traces": [], "token_usage": {"tool_use": 0}}

    start = time.perf_counter()
    llm = get_llm()
    user = f"Question: {state['question']}\n\nAvailable tools:\n{_tool_catalog()}"
    if llm.is_mock:
        decision = _mock_tool_select(state["question"])
        tokens = 0
    else:
        result, raw = await asyncio.to_thread(
            llm.json_invoke,
            TOOL_SELECT_SYSTEM,
            user,
            mock_key="",
            tier="cheap",
            return_meta=True,
        )
        decision, tokens = result, raw.tokens

    calls = decision.get("calls") or []
    if not isinstance(calls, list):
        calls = []
    max_calls = max(0, get_settings().tool_use_max_calls)
    calls = calls[:max_calls]

    outcomes: list[str] = []
    docs: list[dict] = []
    for call in calls:
        if not isinstance(call, dict):
            outcomes.append("invalid-call")
            continue
        name = str(call.get("name", ""))
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            outcomes.append(f"{name}:bad-args")
            continue
        try:
            hits = await dispatch(name, args)
            normalized = _normalize_tool_hits(hits)
            docs.extend(normalized)
            outcomes.append(f"{name}:{len(normalized)}")
        except Exception as exc:  # noqa: BLE001 - 工具失败要降级，不能炸掉整条链路
            reasons = [type(exc).__name__, str(exc)[:60]]
            outcomes.append(f"{name}:failed({'/'.join(reasons)})")

    entry = _trace(
        "tool_use", "select+dispatch",
        f"LLM 选 {len(calls)} 个工具 → " + ", ".join(outcomes) if outcomes else "LLM 选 0 个工具",
        start, tokens,
    )
    _verbose(entry)
    return {
        "tool_docs": docs,
        "traces": [entry],
        "token_usage": {"tool_use": tokens},
    }


def _mock_tool_select(question: str) -> dict:
    """Mock 模式的工具选择：按问题里的领域信号映射，行为可预测、可测试。"""
    q = question.lower()
    calls = []
    if "trial" in q or "nct" in q or "临床试验" in question or "试验" in question:
        calls.append({"name": "clinicaltrials_lookup", "arguments": {"indication": "cancer"}})
    if any(k in q for k in ("ms ", "缩写", "abbreviation", "egfr", "sglt2")):
        calls.append({"name": "umls_expand", "arguments": {"concept": question[:40]}})
    if any(k in q for k in ("report", "病理", "影像", "mri")):
        calls.append({"name": "report_lookup", "arguments": {"keywords": ["mri"]}})
    if not calls:
        calls.append({"name": "umls_expand", "arguments": {"concept": question[:40]}})
    return {"calls": calls}


def make_domain_agent(
    name: str,
    sources: set[str],
    tool_name: str,
    params_fn: Callable[[str, list[str] | None], dict],
):
    """工厂：四个数据域 agent 共享同一套「检索 → 重排 → 工具调用」逻辑。

    差异只在三处：可访问的数据源、要调的专属工具、工具入参抽取函数。
    """

    async def agent(state: AgentState) -> dict:
        start = time.perf_counter()
        queries = state.get("rewritten_queries") or [state["question"]]

        # 检索与工具调用并行：两者无数据依赖，串行只是浪费延迟
        candidates, tool_result = await asyncio.gather(
            asyncio.to_thread(get_retriever().retrieve, queries, settings.retrieve_top_k, sources),
            dispatch(tool_name, params_fn(state["question"], queries)),
            return_exceptions=True,
        )

        if isinstance(candidates, BaseException):
            candidates = await asyncio.to_thread(
                get_retriever().retrieve, queries, settings.retrieve_top_k, sources
            )
        if isinstance(tool_result, BaseException):
            # 不可恢复错误（FatalToolError）与可恢复错误耗尽重试，都只降级本工具，不中断整条流程
            tool_result = None

        # 检索用重写后的多条查询（放宽召回），打分只用「原问题 + 缩写展开」（收紧精度）。
        # 注意：expanded_query 只做语境义项替换，绝不能用重写器输出打分——
        # 那里含 "systematic review" 这类通用词，会让任何文档都"相关"（假 grounded）。
        # rerank 内有同步计算与可能的外部 HTTP，同样不能占用事件循环。
        ranked: list[Evidence] = await asyncio.to_thread(
            get_reranker().rerank, tool_params.expanded_query(state["question"]), candidates
        )
        # 专家节点只做检索与工具调用，不调用 LLM —— token 消耗为 0
        entry = _trace(
            name, "retrieve+rerank",
            f"召回 {len(candidates)} → 重排 {len(ranked)} 条；工具 {'ok' if tool_result else 'skipped'}",
            start, 0,
        )
        _verbose(entry)
        return {
            "candidates": ranked,   # 原始召回交融合节点，不直接当最终证据
            "traces": [entry],
            "token_usage": {name: 0},
        }

    agent.__name__ = name
    return agent


literature_agent = make_domain_agent("literature", {"literature"}, "pubmed_search", tool_params.pubmed_params)
clinical_agent = make_domain_agent("clinical", {"clinical"}, "clinicaltrials_lookup", tool_params.clinical_params)
report_agent = make_domain_agent("report", {"report"}, "report_lookup", tool_params.report_params)
kg_agent = make_domain_agent("kg", {"kg"}, "umls_expand", tool_params.umls_params)


async def fuse(state: AgentState) -> dict:
    """跨域融合节点：并行 agent 的逐域排序 → 一份全局证据序列。

    缺了这一步，生成节点拿到的永远是「第一个数据域的前 k 条」，
    多源召回等于白做。
    """
    start = time.perf_counter()
    candidates: list[Evidence] = state.get("candidates", [])
    # 工具返回的文档转成与检索同构的 Evidence，走同一个 reranker 打分。
    # 不这样做的话，工具调用就只是 trace 里的一行装饰，对答案没有任何实际贡献。
    tool_docs = state.get("tool_docs") or []
    if tool_docs:
        from ..data.corpus import Document

        docs = []
        seen = set()
        for d in tool_docs:
            doc_id = d.get("doc_id", "")
            if not doc_id or doc_id in seen:
                continue
            seen.add(doc_id)
            docs.append(Document(
                doc_id=doc_id, source=d.get("source", "literature"), title=d.get("title", ""),
                text=d.get("text", ""), url=d.get("url", ""), study_type=d.get("study_type", "narrative"),
                evidence_level=d.get("evidence_level", "4"), year=int(d.get("year", 2023) or 2023),
            ))
        tool_evidence = await asyncio.to_thread(
            get_reranker().rerank, tool_params.expanded_query(state["question"]), docs
        )
        candidates = [*candidates, *tool_evidence]
    fused = get_reranker().fuse(candidates, top_k=get_settings().evidence_top_k)
    # 父子检索的第二步：命中的是 300 字的小块，但生成需要上下文。
    # 这里回填**围绕命中句的父文档窗口**（不是父文档开头——长指南的开头永远是目录段）。
    # 注意：snippet 保留原样不动 —— 它是"为什么召回这块"的可解释依据，
    # 而 parent_text 是"读这块周围写了什么"的上下文，两者用途不同不能互相覆盖。
    retriever = get_retriever()
    limit = get_settings().parent_context_chars
    for item in fused:
        parent_id = item.get("parent_id") or item.get("doc_id", "")
        if parent_id:
            item["parent_text"] = retriever.parent_context(
                parent_id, item.get("snippet", ""), limit
            )
    # 记录本轮新增了多少条上一轮没有的证据：一条都没有说明这条查询已经检索枯竭，
    # 再反思一轮只是把同样的检索和生成成本再付一遍。
    prev_ids = set(state.get("fused_ids") or [])
    cur_ids = [e["doc_id"] for e in fused]
    new_count = len(set(cur_ids) - prev_ids)
    entry = _trace(
        "fuse", "cross-domain-fuse",
        f"候选 {len(candidates)} 条（{len({e['source'] for e in candidates})} 个数据域）→ "
        f"全局保留 {len(fused)} 条（新增 {new_count}）",
        start, 0,
    )
    _verbose(entry)
    return {
        "evidences": fused,
        "fused_ids": cur_ids,
        "new_evidence_last_round": new_count,
        "traces": [entry],
        "token_usage": {"fuse": 0},
    }


async def critic(state: AgentState) -> dict:
    start = time.perf_counter()
    evidences: list[Evidence] = state.get("evidences", [])
    high_quality = [e for e in evidences if e["evidence_level"] in ("1", "2")]
    distinct_sources = {e["source"] for e in evidences}

    # 反思判据（可解释、零成本，替代 LLM judge）：
    #   ① 至少 1 条高等级证据（RCT/系统评价/指南，等级 1-2）
    #   ② 至少 2 个独立数据源（单一来源等于单一视角，谈不上可审计）
    #   ③ 证据片段确实命中查询实体（防"检索到了但答非所问"）
    # 早期要求"≥2 条高等级"，在 15 篇文档的玩具语料上把 7/12 问题判为不足——
    # 阈值应与语料规模匹配，这里只保留"最低可信门槛"，宁可在生成侧标注不确定性。
    query_entities = content_tokens(tool_params.expanded_query(state["question"]))
    covered = sum(
        1 for e in evidences if query_entities & content_tokens(f"{e['title']} {e['snippet']}")
    )
    grounded = (
        len(high_quality) >= 1
        and len(distinct_sources) >= 2
        and covered >= 2
    )
    critique = (
        f"证据 {len(evidences)} 条，等级1-2共 {len(high_quality)} 条，"
        f"数据源 {sorted(distinct_sources)}，命中查询实体 {covered} 条；"
        + ("判定充分" if grounded else "判定不足，需补充高等级或更相关的证据")
    )
    # Critic 是基于证据字段的规则判定，不调用 LLM，因此不消耗 token
    entry = _trace("critic", "reflect", critique, start, 0)
    _verbose(entry)
    return {
        "critique": critique,
        "grounded": grounded,
        "traces": [entry],
        "token_usage": {"critic": 0},
    }


REVIEW_OPTIONS: tuple[dict[str, str], ...] = (
    {"decision": "approve", "label": "带不确定性继续生成"},
    {"decision": "refine", "label": "按补充说明再检索一轮"},
    {"decision": "abort", "label": "中止并明确拒答"},
)


async def human_review(state: AgentState) -> dict:
    """Critic 判不足时暂停图，等人工决定后继续。

    `interrupt()` 抛出后节点被保存为「待恢复」；恢复时**整个节点从头重跑**，
    因此函数体里只能有纯计算，不能写库/发通知/累加计数器——否则恢复一次就重复一次。
    返回的 dict 只在人工真正给出决定后才写入状态。

    三种决定的语义：
    - approve：带不确定性继续生成（证据不变，`grounded=False` 会让答案标注局限）；
    - refine：把人工补充说明拼进 `query_focus`，再走一轮检索与验收；
    - abort：不让模型在没有充分证据时补脑，直接输出明确拒答。
    """
    start = time.perf_counter()
    evidences: list[Evidence] = state.get("evidences", [])
    # 防御：已到中断上限就直接放行到生成，不再发第二次确认单
    if state.get("review_count", 0) >= max(1, settings.hitl_max_reviews):
        return {"review_decision": "approve"}

    payload = {
        "reason": "critic_insufficient",
        "question": state.get("question", ""),
        "critique": state.get("critique", ""),
        "evidence_count": len(evidences),
        "high_level_count": sum(1 for e in evidences if e.get("evidence_level") in ("1", "2")),
        "sources": sorted({e.get("source", "") for e in evidences}),
        "top_titles": [e.get("title", "") for e in evidences[:3]],
        "reflection_count": state.get("reflection_count", 0),
        "options": [dict(option) for option in REVIEW_OPTIONS],
    }
    answer = interrupt(payload)

    if isinstance(answer, dict):
        decision = str(answer.get("decision", "approve")).strip().lower()
        note = str(answer.get("note", "")).strip()[:200]
    else:  # 兼容 Command(resume="approve") 这类简写
        decision, note = str(answer).strip().lower(), ""
    if decision not in {"approve", "refine", "abort"}:
        # 未知决策按 approve 处理：若猜成 refine 会白跑一轮检索与生成
        decision, note = "approve", ""

    detail = f"人工确认：{decision}" + (f"（补充：{note}）" if note else "")
    update: dict = {
        "review_count": state.get("review_count", 0) + 1,
        "review_decision": decision,
        "review_note": note,
        "review_payload": payload,
        "traces": [_trace("human_review", "review", detail, start, 0)],
        "token_usage": {},
    }
    if decision == "refine":
        focus = state.get("critique", "")
        if note:
            focus = f"{focus}；人工补充：{note}"
        update["query_focus"] = focus
        # 与 rewrite_again 节点口径一致：人工要求再检索也计入反思轮次，
        # 否则反复点 refine 就能绕过 MAX_REFLECTIONS 把成本拉满
        update["reflection_count"] = state.get("reflection_count", 0) + 1
    return update


async def refuse(state: AgentState) -> dict:
    """人工中止：明确拒答，不调用生成模型。"""
    start = time.perf_counter()
    answer = (
        "已按人工确认中止本次回答：现有证据不足以支撑结论，不做推断。"
        "如需继续，请补充更具体的临床问题或指定数据源后重试。"
    )
    entry = _trace("refuse", "abort", "人工中止，输出明确拒答（不调用生成模型）", start, 0)
    _verbose(entry)
    return {
        "answer": answer,
        "citations": [],
        "citation_claims": 0,
        "citations_verified": [],
        "citations_unverified": [],
        "final": f"{answer}\n\n证据来源：未引用",
        "traces": [entry],
        "token_usage": {"generate": 0},
    }


_WS_RE = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """归一化后再做子串比对：空白折叠 + 小写。

    不做标点剥离：模型若把 "HR 0.69" 改写成 "HR 0.69," 仍应算命中，
    但若把数字改了就必须判定为不匹配——保留标点会让校验更严格而不是更宽松。
    """
    return _WS_RE.sub(" ", text or "").strip().lower()


def evidence_context(item: Evidence) -> str:
    """引用校验与生成共用的"证据原文"。

    两者必须用同一份文本，否则会出现"模型照抄了上下文却被判为编造"，
    或者反过来"quote 只在 snippet 里成立、在父文档里根本不连续"。
    """
    return item.get("parent_text") or item.get("snippet") or ""


def verify_citations(
    raw_citations: list, prompt_evidences: list[Evidence]
) -> tuple[list[str], list[str], int]:
    """校验引用：doc_id 必须在证据集内，且 quote 必须是该证据原文的子串。

    为什么不能只校验 doc_id：模型完全可以引用一篇真实存在、但内容与结论无关的
    文档。ID 校验只证明"这篇文档在证据里"，不证明"这句话出自这篇文档"。
    加上 quote 子串校验，才把"引用存在"升级为"引用可核验"。

    返回 (通过校验的 doc_id 列表, 未通过的说明, 模型声称的**唯一**引用数)。

    声称数按唯一 doc_id 计，不按出现次数：模型会在正文里对同一篇文档反复标注
    [PMID:x]，按次数算会把支持率压到 4/14 这种失真值——看起来像大面积编造，
    实际是同一篇文档被引用了 10 次且全部通过校验。
    """
    by_id = {e["doc_id"]: e for e in prompt_evidences}
    verified: list[str] = []
    rejected: list[str] = []
    claimed: list[str] = []
    for item in raw_citations or []:
        if isinstance(item, dict):
            doc_id = str(item.get("doc_id", "")).strip()
            quote = str(item.get("quote", "")).strip()
        else:  # 兼容旧格式：纯 ID 字符串
            doc_id, quote = str(item).strip(), ""
        if doc_id and doc_id not in claimed:
            claimed.append(doc_id)
        if doc_id not in by_id:
            if f"{doc_id or '(空)'}: 不在证据集内" not in rejected:
                rejected.append(f"{doc_id or '(空)'}: 不在证据集内")
            continue
        if len(quote) < 8:
            if f"{doc_id}: 缺少可核验的原文引用" not in rejected:
                rejected.append(f"{doc_id}: 缺少可核验的原文引用")
            continue
        haystack = normalize_for_match(evidence_context(by_id[doc_id]))
        if normalize_for_match(quote) not in haystack:
            if f"{doc_id}: quote 与证据原文不匹配" not in rejected:
                rejected.append(f"{doc_id}: quote 与证据原文不匹配")
            continue
        if doc_id not in verified:
            verified.append(doc_id)
    return verified, rejected, len(claimed)


async def generate(state: AgentState) -> dict:
    start = time.perf_counter()
    llm = get_llm()
    evidences: list[Evidence] = state.get("evidences", [])
    # 白名单必须严格等于「实际送进 prompt 的集合」。取全部 evidences 会让模型
    # 猜中第 9 条 doc_id 时也能通过校验——证据标签格式很规整，容易被模式化生成。
    top_n = max(1, get_settings().evidence_top_k)
    prompt_evidences = evidences[:top_n]
    # 送进 prompt 的是父文档上下文（有则用），不是 300 字的小块：
    # 只给块会让模型看不到"该剂量""上述试验"的指代对象，答出半截话。
    blocks = "\n".join(
        f"[{e['doc_id']}] ({e['source']}, level {e['evidence_level']}) {e['title']}: "
        f"{evidence_context(e)}"
        for e in prompt_evidences
    )
    caveat = "" if state.get("grounded") else "\n注意：当前证据不足，以下结论仅供参考。"
    user = f"问题：{state['question']}\n\n证据：\n{blocks}{caveat}"
    citation_limit = min(4, len(prompt_evidences))
    if llm.is_mock:
        # Mock 模式：用可追溯的拼装答案，quote 直接取自证据原文，天然可通过校验
        answer = _fallback_answer(state, prompt_evidences)
        verified = [e["doc_id"] for e in prompt_evidences[:citation_limit]]
        rejected: list[str] = []
        claims = len(verified)
        answer_tokens = 0  # 本地拼装，不调用 LLM
    else:
        result, raw = await asyncio.to_thread(
            llm.json_invoke, ANSWER_SYSTEM, user, tier="strong", return_meta=True
        )
        verified, rejected, claims = verify_citations(
            result.get("citations", []), prompt_evidences
        )
        verified = verified[:citation_limit]
        answer = result.get("answer") or _fallback_answer(state, prompt_evidences)
        answer_tokens = raw.tokens
    if rejected:
        logger.debug("引用未通过校验: %s", rejected)
    final = f"{answer}\n\n证据来源：{', '.join(verified) if verified else '未找到可核验的引用'}"
    entry = _trace(
        "generate", "answer",
        f"生成 {len(answer)} 字，可核验引用 {len(verified)}/{claims} 条"
        + (f"，剔除 {len(rejected)} 条" if rejected else ""),
        start, answer_tokens,
    )
    _verbose(entry)
    return {
        "answer": answer,
        "citations": verified,
        "citation_claims": claims,
        "citations_verified": verified,
        "citations_unverified": rejected,
        "final": final,
        "traces": [entry],
        "token_usage": {"generate": answer_tokens},
    }


def _truncate_excerpt(text: str, limit: int = 300) -> str:
    """按句边界截断，避免把数字拦腰切断。

    硬切会把 "38.6 months" 变成 "38.6 month"、把 "3.6%" 变成 "3"——
    数字一断，逐句忠实度的数字闸就会报"数值对不上"。那是截断造出来的假幻觉，
    不是模型的问题，评测里必须把它消掉，否则测的是截断器不是模型。
    """
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind(". "), cut.rfind("。"), cut.rfind("; "))
    if boundary >= limit // 4:
        return cut[: boundary + 1].strip()
    # 没有可用的句边界：切口若落在数字中间，把这个残缺的数字整个去掉。
    tail = re.search(r"\d[\d.,]*$", cut)
    if tail is not None and tail.end() == len(cut):
        following = text[limit : limit + 1]
        if following.isdigit() or following in ".,":
            return cut[: tail.start()].rstrip()
    return cut.rstrip()


def _fallback_answer(state: AgentState, evidences: list[Evidence]) -> str:
    """Mock 模式下拼装可追溯回答，行为与真实模型一致：只引用检索到的证据。

    每条证据只截 300 字展示：父窗口是给模型读的上下文（700 字），
    直接全量拼进答案会让 mock 回答变成一篇长文，在 Web 演示里反而看不清结构。
    """
    top = evidences[:4]
    if not top:
        return "未检索到相关证据，无法给出有依据的回答。"
    lines = [f"针对「{state['question']}」，检索到以下关键证据："]
    for i, e in enumerate(top, 1):
        excerpt = _truncate_excerpt(evidence_context(e), 300)
        lines.append(f"{i}. [{e['doc_id']}] {e['title']}：{excerpt}")
    return "\n".join(lines)
