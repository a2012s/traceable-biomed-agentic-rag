"""A/B 评测：一条命令对比检索链路上每一项改动的实际贡献。

用法：
    python scripts/ab_eval.py                 # 内置档位全跑（离线，秒级）
    python scripts/ab_eval.py --with-external # 额外跑外部重排（需配 RERANKER_API_URL）
    python scripts/ab_eval.py --only-rerank   # 只对比重排开关

为什么需要这个脚本：
README 里的消融表如果靠人手工改 .env 再抄数字，一定会过期——
改了默认值忘了重跑、跑了忘记录、记录了抄错。把对比做成一条命令，
"指标掉了"才是一个可复现的事实，而不是一段回忆。

它同时也是回答"切分/重排到底有没有用"的唯一可信方式：
同一份金标集、同一个 embedding，只改一个变量，看 delta。
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.deps import get_reranker, get_retriever, reset_runtime  # noqa: E402
from src.eval.golden_set import GOLDEN_SET  # noqa: E402
from src.eval.metrics import retrieval_metrics  # noqa: E402

# 每个档位只改一个变量，其余保持默认——否则 delta 无法归因。
# 注意：wide_recall 是图级别（影响 mock 编排器的分派），检索-only 评测里改它没有意义，
# 所以不放在这张表里，要看它请用 `python eval.py --full`。
CONFIGS: list[tuple[str, dict, bool]] = [
    ("RRF 直出（不重排）", {}, False),
    ("内置重排 · tfidf", {}, True),
    ("内置重排 · tfidf · 切分 320", {"chunk_size": 320}, True),
    ("内置重排 · hash 向量", {"embedding_backend": "hash"}, True),
    ("内置重排 · tfidf · 关实体链接", {"entity_linking": 0}, True),
]

EXTERNAL_CONFIGS: list[tuple[str, dict, bool]] = [
    ("外部 cross-encoder", {}, True),
    ("外部 cross-encoder · 切分 320", {"chunk_size": 320}, True),
]

API_EMBEDDING_CONFIGS: list[tuple[str, dict, bool]] = [
    ("真 embedding · api", {"embedding_backend": "api"}, True),
    ("真 embedding · api · 切分 320", {"embedding_backend": "api", "chunk_size": 320}, True),
]

# 所有档位可能触碰的配置项：每次跑之前先整体还原成基线，
# 否则上一档的 chunk_size 会泄漏到下一档，表格里每一行都不再是"只改一个变量"。
TUNABLE = ("chunk_size", "embedding_backend", "entity_linking", "wide_recall", "rerank_candidates")


def _baseline() -> dict:
    s = get_settings()
    return {key: getattr(s, key) for key in TUNABLE}


def _apply(overrides: dict, baseline: dict) -> None:
    """先还原基线，再套用本档覆盖——保证档位之间互不影响。"""
    s = get_settings()
    for key, value in baseline.items():
        object.__setattr__(s, key, value)
    for key, value in overrides.items():
        object.__setattr__(s, key, value)
    reset_runtime()


def _restore(baseline: dict) -> None:
    s = get_settings()
    for key, value in baseline.items():
        object.__setattr__(s, key, value)
    reset_runtime()


def run_config(use_rerank: bool) -> dict:
    """跑一遍检索评估，返回聚合指标与延迟。"""
    retriever = get_retriever()
    reranker = get_reranker() if use_rerank else None
    top_k = get_settings().retrieve_top_k

    recall, mrr, ndcg, essential, precision = [], [], [], [], []
    started = time.perf_counter()
    for case in GOLDEN_SET:
        candidates = retriever.retrieve([case.question], top_k)
        if reranker is None:
            ids = [d.doc_id for d in candidates][:5]
        else:
            ids = [e["doc_id"] for e in reranker.rerank(case.question, candidates)]
        m = retrieval_metrics(ids, case)
        recall.append(m.recall)
        mrr.append(m.mrr)
        ndcg.append(m.ndcg)
        essential.append(m.essential_recall)
        precision.append(m.precision)
    elapsed = (time.perf_counter() - started) * 1000 / len(GOLDEN_SET)
    return {
        "units": retriever.store.count(),
        "recall": statistics.mean(recall),
        "mrr": statistics.mean(mrr),
        "ndcg": statistics.mean(ndcg),
        "essential": statistics.mean(essential),
        "precision": statistics.mean(precision),
        "ms_per_query": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="检索链路 A/B 评测")
    parser.add_argument("--with-external", action="store_true", help="额外跑外部重排档位")
    parser.add_argument("--with-api-embedding", action="store_true", help="额外跑真 embedding 档位")
    parser.add_argument("--only-rerank", action="store_true", help="只对比重排开关")
    args = parser.parse_args()

    configs = list(CONFIGS)
    if args.only_rerank:
        configs = configs[:2]
    if args.with_external:
        configs += EXTERNAL_CONFIGS
    if args.with_api_embedding:
        configs += API_EMBEDDING_CONFIGS

    rows: list[tuple[str, dict]] = []
    baseline = _baseline()
    try:
        for label, overrides, use_rerank in configs:
            _apply(overrides, baseline)
            try:
                rows.append((label, run_config(use_rerank)))
            except Exception as exc:  # noqa: BLE001 - 单个档位失败不应中断整张表
                rows.append((label, {"error": str(exc)[:90]}))
    finally:
        _restore(baseline)

    print()
    print(f"检索 A/B 评测 · {len(GOLDEN_SET)} 条金标 · k=5")
    print("=" * 92)
    header = f"{'档位':<34}{'单元':>6}{'Recall':>9}{'MRR':>8}{'nDCG':>8}{'必需R':>8}{'P@5':>8}{'ms/题':>8}"
    print(header)
    print("-" * 92)
    for label, m in rows:
        if "error" in m:
            print(f"{label:<34} 失败: {m['error']}")
            continue
        print(
            f"{label:<34}{m['units']:>6}{m['recall']:>9.3f}{m['mrr']:>8.3f}"
            f"{m['ndcg']:>8.3f}{m['essential']:>8.3f}{m['precision']:>8.3f}"
            f"{m['ms_per_query']:>8.1f}"
        )
    print("=" * 92)
    print("读法：每行只改一个变量。delta 落在噪声内就不要声称「优化」，")
    print("      这是本项目的默认口径（见 README「指标要能证伪自己」）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
