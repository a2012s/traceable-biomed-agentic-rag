#!/usr/bin/env python3
"""从 eval_runs/<timestamp>/cases.jsonl 离线重算逐句忠实度。

为什么需要这个：忠实度口径迭代了四轮（切分规则 → 跨语言可比性 → 数字硬闸 → 缩写/标题），
每调一次口径就重跑一遍端到端评测，意味着几十次付费模型调用——太贵。
落盘时把答案原文与证据上下文一起存下来，口径改了直接离线重算。

用法：
    python scripts/recompute_faithfulness.py                      # 用最新一次运行
    python scripts/recompute_faithfulness.py eval_runs/2026xxxxTxxxxxxZ
    python scripts/recompute_faithfulness.py <run> --write        # 结果写回 summary.json
                                                    （键名 faithfulness_offline，不覆盖原始键）
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.faithfulness import faithfulness  # noqa: E402


def latest_run(root: Path) -> Path:
    runs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "cases.jsonl").exists())
    if not runs:
        raise SystemExit(f"{root} 下没有可用的运行结果")
    return runs[-1]


def recompute(cases_path: Path) -> dict:
    rows = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for row in rows:
        answer = row.get("answer")
        contexts = row.get("evidence_contexts") or {}
        if not answer or not contexts:
            continue
        m = faithfulness(answer, contexts)
        if m.n_checkable == 0:
            continue
        scored.append(m)

    if not scored:
        raise SystemExit("落盘结果里没有可重算的样本（该次运行可能是检索-only 模式）")

    return {
        "n_cases_recomputed": len(scored),
        "faithfulness": round(statistics.mean(m.faithfulness for m in scored), 3),
        "supported_rate_lexical": round(statistics.mean(m.supported_rate_lexical for m in scored), 3),
        "mean_term_coverage": round(statistics.mean(m.mean_term_coverage for m in scored), 3),
        "mean_numeric_fidelity": round(statistics.mean(m.mean_numeric_fidelity for m in scored), 3),
        "citation_coverage": round(statistics.mean(m.citation_coverage for m in scored), 3),
        "checkable_rate": round(
            statistics.mean(m.n_checkable / m.n_cited for m in scored if m.n_cited), 3
        ),
        "note": "按当前口径从落盘答案离线重算；原始键反映运行时的口径，可能已过时",
    }


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--write"]
    write_back = "--write" in sys.argv
    root = Path("eval_runs")
    target = Path(args[0]) if args else latest_run(root)
    cases_path = target / "cases.jsonl"
    if not cases_path.exists():
        raise SystemExit(f"找不到 {cases_path}")

    result = recompute(cases_path)

    print(f"重算来源: {cases_path}")
    print(f"样本数（可核验）: {result['n_cases_recomputed']}")
    print(f"  忠实度            : {result['faithfulness']:.3f}")
    print(f"  宽松口径（不含数字闸）: {result['supported_rate_lexical']:.3f}")
    print(f"  平均术语覆盖率    : {result['mean_term_coverage']:.3f}")
    print(f"  平均数字保真度    : {result['mean_numeric_fidelity']:.3f}")
    print(f"  结论段带出处率    : {result['citation_coverage']:.3f}")
    print(f"  可核验率          : {result['checkable_rate']:.3f}")

    if write_back:
        summary_path = target / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["summary"]["faithfulness_offline"] = result
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"已写回 {summary_path} 的 faithfulness_offline 键（原始键未覆盖）")


if __name__ == "__main__":
    main()
