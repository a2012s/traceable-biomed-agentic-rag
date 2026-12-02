"""RAG 评估指标：检索侧 + 生成侧，全部确定性可复现（不靠 LLM 打分）。

检索指标（IR 标准）：
- Recall@k     : 相关文档被召回的比例 —— 衡量"漏没漏"
- MRR          : 第一条相关文档排名的倒数 —— 衡量"排得靠不靠前"
- Precision@k  : 前 k 条中相关的比例 —— 衡量"噪不噪"
- nDCG@k       : 分级相关度的归一化折损累积增益 —— 衡量"必需证据排得够不够前"
- Essential R@k: grade=2 的必需文档被召回的比例 —— 最严格的一档

为什么必须加 nDCG：
二值相关度下，"把必需证据排第 1"和"排第 5"得分完全相同（Recall 都是 1），
但两者对生成质量的影响差一个量级。nDCG 用 2^grade-1 做增益、log2(rank+1) 做折损，
才能把重排的真实价值量出来。

生成指标（防幻觉，来自 RAGAS 的忠实度思想但用规则实现）：
- 引用准确率   : 引用中属于金标相关文档的比例 —— 对齐答案与标准答案
- 引用支持率   : 通过 quote 子串校验的引用 / 模型声称的引用数 —— 防"合法 ID + 错误归属"
- 干扰命中率   : 干扰文档进入证据的比例 —— 越低越好，检验主题隔离
- 证据充分率   : Critic 判定 grounded 的比例 —— 衡量反思闭环是否生效
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..rag.chunking import parent_of
from .golden_set import GoldenCase


def bootstrap_ci(
    values: list[float], n: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """有放回重采样给出均值的 (1-alpha) 置信区间。

    固定 seed 保证同一批结果每次得到相同区间——评估报告必须可复现，
    否则「区间变窄了」可能只是随机数换了一次。

    注意 n=50 时区间仍有几个点的宽度，这是诚实的：小样本上的点估计差异
    不应被当作显著性结论。它只标注不确定性，不做显著性检验。
    """
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    k = len(values)
    means = []
    for _ in range(n):
        sample = [values[rng.randrange(k)] for _ in range(k)]
        means.append(sum(sample) / k)
    means.sort()
    lo = means[int(len(means) * alpha / 2)]
    hi = means[min(len(means) - 1, int(len(means) * (1 - alpha / 2)))]
    return round(lo, 3), round(hi, 3)


def normalize_retrieved(ids: list[str]) -> list[str]:
    """把检索单元 id 归一成父文档 id 并保序去重。

    切分后检索返回的是 chunk id（"PMID:x#c1"），金标集标的是父文档。
    不归一会导致所有 chunk 都被判为"未命中金标"，指标直接归零；
    不按父文档去重则同一篇长文档的多个 chunk 会重复计入 Precision，
    把"召回了一篇文档"算成"召回了三篇"。
    """
    out: list[str] = []
    seen: set[str] = set()
    for doc_id in ids:
        parent = parent_of(doc_id)
        if parent in seen:
            continue
        seen.add(parent)
        out.append(parent)
    return out


def ndcg_at_k(ranked_ids: list[str], case: GoldenCase, k: int = 5) -> float:
    """分级相关度的 nDCG@k。

    增益 2^grade-1：grade 2 的权重是 grade 1 的三倍，体现"必需"与"佐证"的差距。
    折损 log2(rank+1)：第 1 位不打折，往后递减。
    """
    gains = [case.grades.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(case.grades.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


@dataclass
class RetrievalMetrics:
    recall: float
    mrr: float
    precision: float
    ndcg: float
    essential_recall: float
    relevant_found: list[str]

    def as_dict(self) -> dict:
        return {
            "recall": round(self.recall, 3),
            "mrr": round(self.mrr, 3),
            "precision": round(self.precision, 3),
            "ndcg": round(self.ndcg, 3),
            "essential_recall": round(self.essential_recall, 3),
            "relevant_found": self.relevant_found,
        }


def retrieval_metrics(retrieved_ids: list[str], case: GoldenCase, k: int = 5) -> RetrievalMetrics:
    top = normalize_retrieved(retrieved_ids)[:k]
    relevant = case.relevant
    hits = [doc_id in relevant for doc_id in top]

    recall = len(set(top) & relevant) / len(relevant) if relevant else 0.0
    mrr = 0.0
    for rank, doc_id in enumerate(top, start=1):
        if doc_id in relevant:
            mrr = 1.0 / rank
            break
    precision = sum(hits) / len(top) if top else 0.0
    essential = case.essential
    essential_recall = len(set(top) & essential) / len(essential) if essential else 1.0
    return RetrievalMetrics(
        recall=recall,
        mrr=mrr,
        precision=precision,
        ndcg=ndcg_at_k(top, case, k),
        essential_recall=essential_recall,
        relevant_found=[d for d in top if d in relevant],
    )


@dataclass
class AbstentionMetrics:
    """拒答质量：语料外问题该拒的有没有拒。

    三个口径要分开看，混在一起会掩盖问题：
    - refused:        grounded=False（判了证据不足）——最关键，false grounded 是最危险的
    - clean_refusals: grounded=False 且证据条数=0——没硬凑证据
    - with_noise:     grounded=False 但仍带回了弱相关证据——判对了，证据是噪音
    """

    n_cases: int
    refused: int
    clean_refusals: int
    false_grounded: list[str]
    noise_docs: list[str]

    @property
    def with_noise(self) -> int:
        return self.refused - self.clean_refusals

    def as_dict(self) -> dict:
        return {
            # 键名带前缀：不能叫 n_cases，否则会覆盖 summary 里检索侧的样本数
            "n_negative": self.n_cases,
            "abstention_rate": round(self.refused / self.n_cases, 3) if self.n_cases else 0.0,
            "clean_refusal_rate": round(self.clean_refusals / self.n_cases, 3) if self.n_cases else 0.0,
            "noise_evidence_rate": round(self.with_noise / self.n_cases, 3) if self.n_cases else 0.0,
            "false_grounded": self.false_grounded,
            "noise_docs": sorted(set(self.noise_docs)),
        }


def abstention_metrics(cases: list[tuple[str, bool, list[str]]]) -> AbstentionMetrics:
    """cases: (question, grounded, evidence_ids)，衡量"没证据时会不会硬编"。

    为什么单独测：假 grounded（语料外问题被判证据充分）比答错危险得多——
    答错会被发现，假 grounded 看起来有据可依，读者无法察觉。
    """
    refused = clean = 0
    false_grounded: list[str] = []
    noise_docs: list[str] = []
    for question, grounded, evidence_ids in cases:
        if grounded:
            false_grounded.append(question)
            continue
        refused += 1
        if evidence_ids:
            noise_docs.extend(evidence_ids)
        else:
            clean += 1
    return AbstentionMetrics(
        n_cases=len(cases),
        refused=refused,
        clean_refusals=clean,
        false_grounded=false_grounded,
        noise_docs=noise_docs,
    )


def refusal_confusion(positive_grounded: list[bool], negative_grounded: list[bool]) -> dict:
    """把正负样本合起来看拒答决策的混淆矩阵。

    这四个数是 RAG 里很少被分开报、但最能说明问题的一组：
    - TP 语料外且拒答        （正确拒答）
    - FN 语料外却判证据充分  （假 grounded —— 最危险）
    - FP 语料内却拒答        （过拒 over-refusal —— 同样是当下热点问题）
    - TN 语料内且给出答案    （正常应答）

    注意 FP 不一定是 bug：有些正样本确实证据不足，拒答是对的。
    所以本函数只给数字，"过拒"是否合理需要人工看具体样本。
    """
    tp = sum(1 for g in negative_grounded if not g)
    fn = sum(1 for g in negative_grounded if g)
    fp = sum(1 for g in positive_grounded if not g)
    tn = sum(1 for g in positive_grounded if g)
    return {
        "abstention_recall": round(tp / (tp + fn), 3) if (tp + fn) else 0.0,
        "abstention_precision": round(tp / (tp + fp), 3) if (tp + fp) else 0.0,
        "false_grounded_rate": round(fn / (tp + fn), 3) if (tp + fn) else 0.0,
        "over_refusal_rate": round(fp / (fp + tn), 3) if (fp + tn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


@dataclass
class GenerationMetrics:
    citation_precision: float
    citation_support_rate: float
    distractor_leakage: float
    grounded: bool
    hallucinated_citations: list[str]
    unverified_citations: list[str]

    def as_dict(self) -> dict:
        return {
            "citation_precision": round(self.citation_precision, 3),
            "citation_support_rate": round(self.citation_support_rate, 3),
            "distractor_leakage": round(self.distractor_leakage, 3),
            "grounded": self.grounded,
            "hallucinated_citations": self.hallucinated_citations,
            "unverified_citations": self.unverified_citations,
        }


def generation_metrics(
    citation_ids: list[str],
    evidence_ids: list[str],
    case: GoldenCase,
    grounded: bool,
    citation_claims: int = 0,
    unverified: list[str] | None = None,
) -> GenerationMetrics:
    """三件事分开衡量：
    - hallucinated_citations: 引用了证据里不存在的 ID（生成侧自检，防编造）
    - citation_precision:     引用中真正属于金标相关文档的比例（对齐答案与标准答案）
    - citation_support_rate:  通过 quote 校验的比例（防"合法 ID + 错误归属"）

    早期版本把 citation_precision 定义成"引用是否在证据中"，而生成节点已经过滤过
    非法引用，指标恒为 1.0 —— 等于没测。改为对齐金标集才有区分度。
    """
    valid = {parent_of(i) for i in evidence_ids}
    hallucinated = [c for c in citation_ids if parent_of(c) not in valid]
    hits = sum(1 for c in citation_ids if parent_of(c) in case.relevant)
    precision = hits / len(citation_ids) if citation_ids else 0.0
    # 支持率的分母是模型"声称"的引用数，不是通过校验后的数量——
    # 用后者做分母永远是 100%，那正是本次要修掉的自我印证。
    support = len(citation_ids) / citation_claims if citation_claims else (1.0 if citation_ids else 0.0)
    leakage = len(set(valid) & case.distractors) / len(case.distractors) if case.distractors else 0.0
    return GenerationMetrics(
        citation_precision=precision,
        citation_support_rate=min(1.0, support),
        distractor_leakage=leakage,
        grounded=grounded,
        hallucinated_citations=hallucinated,
        unverified_citations=list(unverified or []),
    )
