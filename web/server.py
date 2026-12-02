"""FastAPI 演示后端：把 LangGraph 的 run() 暴露成可点击的单页。

安全约束：默认强制 Mock 模式，公网演示不会调用 .env 里的付费 API。
只有显式设置 WEB_ALLOW_REAL_LLM=1 才允许真实模型（本地调试用）。
必须在导入任何 src.* 之前完成这个设置 —— config.get_settings() 会缓存配置。

生产化增量（默认值保持离线 Demo 行为不变）：
- asyncio.Semaphore 限并发 + 单请求超时，避免多 worker 下雪崩；
- request_id 贯穿响应头与响应体，便于跨日志定位；
- /api/metrics 暴露请求数、错误数、延迟分位、缓存命中率；
- 答案缓存命中直接跳过图执行（键含语料版本与模型档位）；
- HITL：Critic 判证据不足时返回 interrupted=True + 确认单，/api/ask/resume 续跑。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid

if os.environ.get("WEB_ALLOW_REAL_LLM", "0") != "1":
    os.environ["LLM_PROVIDER"] = "mock"

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agents.graph import resume as resume_graph
from src.agents.graph import run as run_graph
from src.cache import normalize_question
from src.config import get_settings
from src.eval.faithfulness import faithfulness
from src.feedback import get_store
from src.observability import metrics

WEB_DIR = Path(__file__).resolve().parent
INDEX_HTML = WEB_DIR / "index.html"
settings = get_settings()

app = FastAPI(
    title="Agentic RAG · 交互式演示",
    description="多智能体 RAG 决策链与引用溯源可视化",
    version="0.3.0",
)

EXAMPLES = [
    "EGFR 突变非小细胞肺癌的一线治疗方案是什么？",
    "MS 的诊断标准是什么？",
    "mass spectrometry 质谱分析在血清蛋白定量中的应用",
    "CRISPR base editing 在镰状细胞病中的长期安全性如何？",
]

AGENT_LABELS = {
    "orchestrator": "编排器",
    "query_rewriter": "查询重写",
    "literature": "文献 agent",
    "clinical": "临床试验 agent",
    "report": "影像报告 agent",
    "kg": "知识图谱 agent",
    "fuse": "跨域融合",
    "critic": "Critic 验收",
    "reflect-loop": "反思回流",
    "human_review": "人工确认",
    "refuse": "人工中止",
    "generate": "答案生成",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    thread_id: str | None = Field(default=None, max_length=100)
    # 多轮上下文：只传问题和答案文本，不传内部状态（避免旧证据污染新一轮）
    history: list[dict] = Field(default_factory=list, max_length=10)


class FeedbackRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    rating: int = Field(ge=-1, le=1)
    reason: str = Field(default="", max_length=200)
    request_id: str = Field(default="", max_length=64)


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=100)
    # approve=带不确定性继续生成 / refine=按补充说明再检索 / abort=中止并拒答
    decision: str = Field(pattern="^(approve|refine|abort)$")
    note: str = Field(default="", max_length=200)


def _mode() -> str:
    return "mock" if settings.is_mock else "real"


_semaphore = asyncio.Semaphore(max(1, settings.max_concurrency))

# 只接受字母数字与短横线：客户端传来的 id 会回显到响应头与日志，
# 不校验就等于开放日志注入/响应头注入（换行符、控制字符、超长串）。
_REQ_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def _request_id(request: Request) -> str:
    incoming = request.headers.get("x-request-id", "")
    return incoming if _REQ_ID_RE.match(incoming) else metrics.new_request_id()


async def _execute(question: str, thread_id: str | None, history: list[dict] | None = None) -> dict:
    """带并发闸门与超时的链路执行。

    中断态同样走这条路径：图停在 human_review 就立即返回，检查点留在内存/磁盘里，
    不会长期占着信号量——否则一次没人点确认的请求会卡死整个演示页。
    """
    async with _semaphore:
        return await asyncio.wait_for(
            run_graph(question.strip(), verbose=False, thread_id=thread_id, history=history),
            timeout=settings.request_timeout_s,
        )


async def _execute_resume(thread_id: str, decision: str, note: str) -> dict:
    async with _semaphore:
        return await asyncio.wait_for(
            resume_graph(thread_id, decision, note),
            timeout=settings.request_timeout_s,
        )


def _faithfulness_payload(state: dict) -> dict:
    """逐句忠实度：结论段挂没挂出处、挂了的能不能被证据撑住。

    与批量评测共用 `src/eval/faithfulness.py` 的同一套实现——演示页看到的数字
    和 `eval.py --full` 算出来的必须是同一个口径，两套口径互相印证不了。
    """
    contexts = {
        e.get("doc_id", ""): " ".join(
            filter(None, [e.get("title", ""), e.get("parent_text") or e.get("snippet") or ""])
        )
        for e in state.get("evidences", [])
    }
    m = faithfulness(state.get("answer", ""), contexts)
    return {
        "n_segments": m.n_segments,
        "n_cited": m.n_cited,
        "n_checkable": m.n_checkable,
        "n_supported": m.n_supported,
        "faithfulness": round(m.faithfulness, 3),
        "unsupported": m.unsupported[:3],
    }


def _payload(state: dict, request_id: str, latency_ms: float) -> dict:
    return {
        "request_id": request_id,
        "question": state.get("question", ""),
        "answer": state.get("answer", ""),
        "final": state.get("final", ""),
        "citations": state.get("citations", []),
        # 引用核验：声称数 vs 通过 quote 子串校验的数量。
        # 前端据此显示"4/5 条引用可在原文中定位"，比只给 ID 列表诚实得多。
        "citation_claims": state.get("citation_claims", 0),
        "citations_verified": state.get("citations_verified", []),
        "citations_unverified": state.get("citations_unverified", []),
        # 逐句忠实度：答案里的结论有没有超出证据。引用全对不等于结论被支撑，
        # 这两个口径必须分开报。
        "faithfulness": _faithfulness_payload(state),
        "evidences": state.get("evidences", []),
        "traces": state.get("traces", []),
        "plan": state.get("plan", ""),
        "dispatch": state.get("dispatch", []),
        "rewritten_queries": state.get("rewritten_queries", []),
        "query_focus": state.get("query_focus", ""),
        "critique": state.get("critique", ""),
        "grounded": bool(state.get("grounded", False)),
        "reflection_count": state.get("reflection_count", 0),
        # HITL：被中断时 answer 为空，前端据 interrupted/review 弹确认面板，
        # 再用 thread_id 调 /api/ask/resume 续跑
        "interrupted": bool(state.get("interrupted", False)),
        "review": state.get("review") or None,
        "review_count": state.get("review_count", 0),
        "review_decision": state.get("review_decision", ""),
        "thread_id": state.get("thread_id", ""),
        "token_usage": state.get("token_usage", {}),
        "latency_ms": round(latency_ms, 1),
        "mode": _mode(),
        "cache_hit": bool(state.get("cache_hit", False)),
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "mode": _mode(),
        "engine": "LangGraph + 本地向量库 + TF-IDF",
        "checkpointer": settings.checkpointer,
        "max_concurrency": settings.max_concurrency,
        "cache_ttl_s": settings.answer_cache_ttl_s,
        "hitl": bool(settings.hitl_enabled),
    }


@app.get("/api/examples")
async def examples() -> dict:
    return {"examples": EXAMPLES, "agent_labels": AGENT_LABELS}


@app.get("/api/metrics")
async def get_metrics() -> dict:
    """进程内指标快照；多实例部署时由网关/监控聚合。"""
    return metrics.snapshot()


@app.post("/api/feedback")
async def submit_feedback(req: FeedbackRequest) -> dict:
    """记录赞/踩。只存问题哈希，不存问题原文（隐私最小化）。"""
    import hashlib

    store = get_store()
    if store is None:
        raise HTTPException(status_code=404, detail="反馈功能未开启（FEEDBACK_ENABLED=1）")
    if req.rating not in (-1, 1):
        raise HTTPException(status_code=422, detail="rating 只能是 -1 或 1")
    question_hash = hashlib.sha256(normalize_question(req.question).encode()).hexdigest()[:16]
    store.add(question_hash, req.rating, req.reason, req.request_id, _mode())
    return {"ok": True}


@app.get("/api/feedback/summary")
async def feedback_summary() -> dict:
    store = get_store()
    if store is None:
        raise HTTPException(status_code=404, detail="反馈功能未开启（FEEDBACK_ENABLED=1）")
    return store.summary()


@app.post("/api/ask")
async def ask(req: AskRequest, request: Request) -> JSONResponse:
    """跑一次完整问答，返回决策链 + 证据 + 答案。

    开启 HITL 且 Critic 判证据不足时，返回 `interrupted=true` 与确认单（answer 为空），
    调用方拿 `thread_id` 调 /api/ask/resume 给出决定后续跑。
    """
    request_id = _request_id(request)
    started = time.perf_counter()
    metrics.start()
    ok = False
    try:
        # 自己生成 thread_id：中断后续跑要靠它找回检查点，不能指望客户端回传
        thread_id = req.thread_id or f"web-{uuid.uuid4().hex[:16]}"
        state = await _execute(req.question, thread_id, req.history)
        payload = _payload(state, request_id, (time.perf_counter() - started) * 1000)
        ok = True
        return JSONResponse(payload, headers={"X-Request-ID": request_id})
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"链路超时（{settings.request_timeout_s}s）[{request_id}]") from exc
    except Exception as exc:  # noqa: BLE001 - 演示页需要把失败原因显示给用户
        raise HTTPException(status_code=500, detail=f"链路执行失败（{request_id}）：{exc}") from exc
    finally:
        metrics.finish(started, ok=ok)


@app.post("/api/ask/resume")
async def ask_resume(req: ResumeRequest, request: Request) -> JSONResponse:
    """按人工决定续跑被中断的请求。

    thread_id 不存在待恢复检查点时返回 409：这通常是页面刷新后重复点击，
    或请求已超时被清理，需要重新提问而不是重试同一个 id。
    """
    request_id = _request_id(request)
    started = time.perf_counter()
    metrics.start()
    ok = False
    try:
        state = await _execute_resume(req.thread_id, req.decision, req.note)
        payload = _payload(state, request_id, (time.perf_counter() - started) * 1000)
        ok = True
        return JSONResponse(payload, headers={"X-Request-ID": request_id})
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"续跑超时（{settings.request_timeout_s}s）[{request_id}]") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"续跑失败（{request_id}）：{exc}") from exc
    finally:
        metrics.finish(started, ok=ok)


@app.post("/api/ask/stream")
async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
    """SSE 流式返回。

    当前图执行是整条链路终止语义（generate 节点一次性返回），因此推送粒度为
    「链路完成」这一帧；token 级流式需把 generate 节点改成 stream 客户端，
    属于后续改造，不在本次范围。保留 SSE 端点是为了前端接入方式与生产一致。
    """
    request_id = _request_id(request)
    started = time.perf_counter()
    metrics.start()

    async def events():
        ok = False
        try:
            thread_id = req.thread_id or f"web-{uuid.uuid4().hex[:16]}"
            state = await _execute(req.question, thread_id, req.history)
            payload = _payload(state, request_id, (time.perf_counter() - started) * 1000)
            yield f"event: result\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "event: done\ndata: {}\n\n"
            ok = True
        except asyncio.TimeoutError:
            yield f"event: error\ndata: {json.dumps({'message': '链路超时', 'request_id': request_id}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"event: error\ndata: {json.dumps({'message': str(exc), 'request_id': request_id}, ensure_ascii=False)}\n\n"
        finally:
            metrics.finish(started, ok=ok)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Request-ID": request_id},
    )
