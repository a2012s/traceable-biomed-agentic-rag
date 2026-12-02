"""评估运行器：本地检索评估（无需 LLM）+ 端到端流程评估（可选）。

用法：
    python eval.py                 # 检索评估，秒级，无需 key
    python eval.py --full          # 端到端，跑真实 LLM 与反思闭环
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..agents.graph import run as run_graph
from ..config import get_settings
from ..deps import get_reranker, get_retriever
from .faithfulness import FaithfulnessMetrics, faithfulness
from .golden_set import GOLDEN_SET
from .metrics import (
    AbstentionMetrics,
    GenerationMetrics,
    RetrievalMetrics,
    abstention_metrics,
    bootstrap_ci,
    generation_metrics,
    refusal_confusion,
    retrieval_metrics,
)
from .negative_set import NEGATIVE_SET


@dataclass
class EvalReport:
    mode: str
    backend: dict
    retrieval: list[tuple[str, RetrievalMetrics]] = field(default_factory=list)
    generation: list[tuple[str, GenerationMetrics]] = field(default_factory=list)
    # 负样本：(question, grounded, evidence_ids)
    negative: list[tuple[str, bool, list[str]]] = field(default_factory=list)
    # 逐句忠实度：(question, metrics)
    faithful: list[tuple[str, FaithfulnessMetrics]] = field(default_factory=list)
    # 答案原文与证据上下文：随逐样本明细一起落盘，
    # 指标口径改动后可以离线重算，不用重跑整条链路。
    answers: dict[str, str] = field(default_factory=dict)
    contexts: dict[str, dict[str, str]] = field(default_factory=dict)
    # 跑挂的样本：写进汇总，报告里必须能看到"有 N 条没跑成"
    errors: list[str] = field(default_factory=list)

    def abstention(self) -> AbstentionMetrics | None:
        return abstention_metrics(self.negative) if self.negative else None

    def summary(self) -> dict:
        out = {
            "mode": self.mode,
            "backend": self.backend,
            "n_cases": len(self.retrieval),
        }
        if self.errors:
            # 失败样本必须出现在汇总里：悄悄少跑几条会让所有均值失去意义
            out["n_errors"] = len(self.errors)
        if self.retrieval:
            recall = [m.recall for _, m in self.retrieval]
            mrr = [m.mrr for _, m in self.retrieval]
            precision = [m.precision for _, m in self.retrieval]
            ndcg = [m.ndcg for _, m in self.retrieval]
            essential = [m.essential_recall for _, m in self.retrieval]
            out.update({
                "mean_recall": round(statistics.mean(recall), 3),
                "recall_ci95": bootstrap_ci(recall),
                "mean_mrr": round(statistics.mean(mrr), 3),
                "mrr_ci95": bootstrap_ci(mrr),
                "mean_precision": round(statistics.mean(precision), 3),
                "precision_ci95": bootstrap_ci(precision),
                "mean_ndcg": round(statistics.mean(ndcg), 3),
                "ndcg_ci95": bootstrap_ci(ndcg),
                "mean_essential_recall": round(statistics.mean(essential), 3),
            })
        if self.generation:
            cp = [m.citation_precision for _, m in self.generation]
            cs = [m.citation_support_rate for _, m in self.generation]
            out.update({
                "mean_citation_precision": round(statistics.mean(cp), 3),
                "citation_precision_ci95": bootstrap_ci(cp),
                "mean_citation_support_rate": round(statistics.mean(cs), 3),
                "mean_distractor_leakage": round(
                    statistics.mean(m.distractor_leakage for _, m in self.generation), 3
                ),
                "grounded_rate": round(
                    statistics.mean(1.0 if m.grounded else 0.0 for _, m in self.generation), 3
                ),
            })
        if self.faithful:
            # 忠实度只在"有答案"时才有意义：拒答的答案本来就没有结论句，
            # 把它算进分母会把拒答能力好的系统误判成忠实度低。
            scored = [(q, m) for q, m in self.faithful if m.n_cited > 0]
            # 可核验段为空的极端情形（全拒答 / 全是不可核验的中文结论）要兜住：
            # statistics.mean([]) 会抛 StatisticsError，报告不能因为分母为零就崩。
            checkable = [(q, m) for q, m in scored if m.n_checkable > 0]
            if checkable:
                out.update({
                    "faithfulness": round(
                        statistics.mean(m.faithfulness for _, m in checkable), 3),
                    # 不含数字闸的口径：与 faithfulness 的差 = 数字闸抓到的编造
                    "supported_rate_lexical": round(
                        statistics.mean(m.supported_rate_lexical for _, m in checkable), 3),
                    "mean_term_coverage": round(
                        statistics.mean(m.mean_term_coverage for _, m in checkable), 3),
                    "mean_numeric_fidelity": round(
                        statistics.mean(m.mean_numeric_fidelity for _, m in checkable), 3),
                })
            # 可核验比例：忠实度的分母只占挂引用结论的多少
            if scored:
                out["checkable_rate"] = round(
                    statistics.mean(m.n_checkable / m.n_cited for _, m in scored), 3)
                out["citation_coverage"] = round(
                    statistics.mean(m.citation_coverage for _, m in scored), 3)
        abstention = self.abstention()
        if abstention is not None:
            out.update(abstention.as_dict())
            positive_grounded = [
                bool(m.grounded) for _, m in self.generation
            ] or [True] * len(self.retrieval)
            negative_grounded = [g for _, g, _ in self.negative]
            out.update(refusal_confusion(positive_grounded, negative_grounded))
        return out

    def by_split(self) -> dict:
        """按 dev/test 分层报告：test 不参与调参，只看最终泛化。"""
        by_q = {q: i for i, (q, _) in enumerate(self.retrieval)}
        result = {}
        for split in ("dev", "test"):
            indices = [
                by_q[c.question] for c in GOLDEN_SET if c.split == split and c.question in by_q
            ]
            if not indices:
                continue
            result[split] = {
                "n": len(indices),
                "recall": round(statistics.mean(self.retrieval[i][1].recall for i in indices), 3),
                "mrr": round(statistics.mean(self.retrieval[i][1].mrr for i in indices), 3),
                "precision": round(statistics.mean(self.retrieval[i][1].precision for i in indices), 3),
                "ndcg": round(statistics.mean(self.retrieval[i][1].ndcg for i in indices), 3),
            }
        return result

    def write_cases(self, out_dir: str | Path | None = None) -> Path:
        """落逐样本明细：指标掉了能定位是哪几条、哪一路召回出了问题。"""
        root = Path(out_dir) if out_dir else Path("eval_runs")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = root / stamp
        target.mkdir(parents=True, exist_ok=True)
        by_q_gen = dict(self.generation)
        by_q_case = {c.question: c for c in GOLDEN_SET}
        with (target / "cases.jsonl").open("w", encoding="utf-8") as fh:
            by_q_faith = dict(self.faithful)
            for question, metrics in self.retrieval:
                case = by_q_case.get(question)
                gen = by_q_gen.get(question)
                faith = by_q_faith.get(question)
                row = {
                    "question": question,
                    "split": case.split if case else "unknown",
                    "note": case.note if case else "",
                    "grades": dict(case.grades) if case else {},
                    "relevant": sorted(case.relevant) if case else [],
                    "distractors": sorted(case.distractors) if case else [],
                    "retrieval": metrics.as_dict(),
                    "generation": gen.as_dict() if gen else None,
                    "faithfulness": faith.as_dict() if faith else None,
                    # 答案与证据原文一起落盘：指标口径改了可以离线重算，
                    # 不用把整条链路（几十次模型调用）重跑一遍。
                    # 只在端到端模式下有内容，检索-only 模式不带。
                    "answer": self.answers.get(question, ""),
                    "evidence_contexts": self.contexts.get(question, {}),
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        (target / "summary.json").write_text(
            json.dumps({"summary": self.summary(), "by_split": self.by_split()},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self.negative:
            # 负样本单独落盘：拒答失败（假 grounded）是最该被逐条复查的样本
            with (target / "negative_cases.jsonl").open("w", encoding="utf-8") as fh:
                for question, grounded, evidence_ids in self.negative:
                    fh.write(json.dumps({
                        "question": question,
                        "grounded": grounded,
                        "evidence_ids": evidence_ids,
                        "verdict": "假 grounded" if grounded else ("带噪音拒答" if evidence_ids else "干净拒答"),
                    }, ensure_ascii=False) + "\n")
        return target


async def evaluate(full: bool = False, save_cases: bool = True) -> EvalReport:
    settings = get_settings()
    # 复用运行时单例：与线上走同一套检索/重排实现，评估结果才有代表性
    retriever = get_retriever()
    reranker = get_reranker()
    report = EvalReport(
        mode="end-to-end" if full else "retrieval-only",
        backend=retriever.backend_info(),
    )

    for idx, case in enumerate(GOLDEN_SET, 1):
        if full:
            # 真实模型下单条要几十秒，全量 76 条接近一小时。没有进度输出时，
            # 终端里一片空白，分不清是在跑还是卡住了。
            print(f"[eval] {idx}/{len(GOLDEN_SET)} {case.question}", flush=True)
            try:
                result = await run_graph(case.question, verbose=False)
            except Exception as exc:  # noqa: BLE001 - 单条失败不该让 76 条全崩
                # 一条失败只丢这一条：全量跑接近一小时，
                # 为了个别授权/超时错误把整轮结果扔掉太浪费。
                report.errors.append(f"{case.question}: {type(exc).__name__}: {exc}")
                print(f"[eval]   ⚠ 该条失败，跳过：{exc}", flush=True)
                continue
            evidence_ids = [e["doc_id"] for e in result.get("evidences", [])]
            citations = result.get("citations", [])
            report.retrieval.append((case.question, retrieval_metrics(evidence_ids, case)))
            report.generation.append((
                case.question,
                generation_metrics(
                    citations,
                    evidence_ids,
                    case,
                    bool(result.get("grounded")),
                    citation_claims=int(result.get("citation_claims") or 0),
                    unverified=result.get("citations_unverified") or [],
                ),
            ))
            # 逐段忠实度：对照文本必须与模型实际看到的完全一致（标题 + 父窗口正文），
            # 否则标题里的词会被算成"不被支撑"，测的是口径不一致而不是模型幻觉。
            contexts = {
                e["doc_id"]: " ".join(
                    filter(None, [e.get("title", ""), e.get("parent_text") or e.get("snippet") or ""])
                )
                for e in result.get("evidences", [])
            }
            report.faithful.append(
                (case.question, faithfulness(result.get("answer", ""), contexts))
            )
            report.answers[case.question] = result.get("answer", "")
            report.contexts[case.question] = contexts
        else:
            candidates = retriever.retrieve([case.question], settings.retrieve_top_k)
            ranked = reranker.rerank(case.question, candidates)
            ids = [e["doc_id"] for e in ranked]
            report.retrieval.append((case.question, retrieval_metrics(ids, case)))

    if full:
        # 负样本：语料外问题该拒的有没有拒。这一步必须跑完整条图，
        # 因为拒答是编排 + 检索 + Critic + 生成四层共同的结果，
        # 只跑检索看不到"最终会不会硬编"。
        for idx, case in enumerate(NEGATIVE_SET, 1):
            print(f"[eval] 负样本 {idx}/{len(NEGATIVE_SET)} {case.question}", flush=True)
            try:
                result = await run_graph(case.question, verbose=False)
            except Exception as exc:  # noqa: BLE001 - 同上
                report.errors.append(f"[负样本] {case.question}: {type(exc).__name__}: {exc}")
                print(f"[eval]   ⚠ 该条失败，跳过：{exc}", flush=True)
                continue
            evidence_ids = [e["doc_id"] for e in result.get("evidences", [])]
            report.negative.append(
                (case.question, bool(result.get("grounded")), evidence_ids)
            )

    if save_cases:
        target = report.write_cases()
        print(f"[eval] 逐样本明细已写入 {target}")
    return report


def print_report(report: EvalReport) -> None:
    print("=" * 72)
    print(f" RAG 评估报告 · {report.mode}")
    print("=" * 72)
    print(f" 后端: {report.backend}")
    print()
    for question, metrics in report.retrieval:
        d = metrics.as_dict()
        print(f" [{question}]")
        print(
            f"   Recall@5={d['recall']:.3f}  MRR={d['mrr']:.3f}  "
            f"Precision@5={d['precision']:.3f}  nDCG@5={d['ndcg']:.3f}  "
            f"必需召回={d['essential_recall']:.3f}"
        )
        print(f"   命中: {d['relevant_found']}")
        if report.generation:
            gen = next((m for q, m in report.generation if q == question), None)
            if gen:
                g = gen.as_dict()
                print(
                    f"   引用准确率={g['citation_precision']:.3f}  "
                    f"引用支持率={g['citation_support_rate']:.3f}  "
                    f"干扰泄漏={g['distractor_leakage']:.3f}  grounded={g['grounded']}"
                )
                if g["hallucinated_citations"]:
                    print(f"   ⚠ 幻觉引用: {g['hallucinated_citations']}")
                if g["unverified_citations"]:
                    print(f"   ⚠ 未通过 quote 校验: {g['unverified_citations']}")
            faith = next((m for q, m in report.faithful if q == question), None)
            if faith and faith.n_cited:
                print(
                    f"   忠实度={faith.faithfulness:.3f}  结论段 {faith.n_cited}/{faith.n_segments} "
                    f"带出处  可核验 {faith.n_checkable}  受支撑 {faith.n_supported}/{faith.n_checkable}"
                )
                for segment in faith.unsupported[:2]:
                    print(f"   ⚠ 不被支撑: {segment[:90]}")
                for segment in faith.uncheckable[:1]:
                    print(f"   ○ 不可表层核验: {segment[:90]}")
                for segment in faith.untagged[:1]:
                    print(f"   ○ 无出处断言: {segment[:90]}")
        print()
    if report.errors:
        print(f"--- 失败样本（{len(report.errors)} 条，未计入统计）---")
        for err in report.errors:
            print(f" [失败] {err[:150]}")
    print("--- 汇总 ---")
    for key, value in report.summary().items():
        print(f" {key}: {value}")
    if report.negative:
        print("--- 负样本（语料外应拒答）---")
        for question, grounded, evidence_ids in report.negative:
            verdict = "假 grounded ⚠" if grounded else ("带噪音拒答" if evidence_ids else "干净拒答")
            print(f" [{verdict}] {question}")
            if evidence_ids:
                print(f"    误召回: {evidence_ids[:4]}")
        # 过拒：语料内却拒答了。这些**不一定是 bug**——有些题确实证据不足，
        # 拒答是对的。列出来是为了人工判断，而不是当成错误率扣分。
        over_refused = [q for q, m in report.generation if not m.grounded]
        if over_refused:
            print(f"--- 过拒（语料内但判证据不足，共 {len(over_refused)} 条）---")
            for question in over_refused:
                print(f" [过拒] {question}")
    print("--- 分层（dev 调参 / test 仅报告）---")
    for split, values in report.by_split().items():
        print(f" {split}: {values}")
    print(" 注：n=50 的置信区间仍只用于标注不确定性，不构成显著性结论。")
