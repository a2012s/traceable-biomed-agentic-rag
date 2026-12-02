"""评测运行器的行为测试。

这个模块负责把几十次模型调用串起来，逻辑不多但一旦出错代价很大：
全量评测接近一小时，一处异常把整轮结果扔掉，前面付的钱全白花。
所以这里锁三件事：单条失败不拖垮全量、失败样本必须出现在汇总里、落盘明细带得上答案原文。
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.eval import runner as runner_mod
from src.eval.golden_set import GOLDEN_SET
from src.eval.negative_set import NEGATIVE_SET


class TestRunnerResilience(unittest.TestCase):
    def _fake_graph(self, fail_on: int = -1, calls: list[str] | None = None):
        counter = {"n": 0}

        async def fake_run(question: str, verbose: bool = False) -> dict:
            counter["n"] += 1
            if calls is not None:
                calls.append(question)
            if fail_on >= 0 and counter["n"] == fail_on:
                raise RuntimeError("模拟的单条失败")
            return {
                "question": question,
                "answer": "结论：中位总生存期 38.6 个月 [PMID:37423117]。",
                "evidences": [{
                    "doc_id": "PMID:37423117",
                    "title": "SGLT2 inhibitors and cardiovascular outcomes",
                    "parent_text": "Osimertinib achieved a median overall survival of 38.6 months.",
                    "source": "literature",
                }],
                "citations": ["PMID:37423117"],
                "citation_claims": 1,
                "citations_verified": ["PMID:37423117"],
                "citations_unverified": [],
                "grounded": True,
            }

        return fake_run

    def test_failing_case_is_skipped_not_fatal(self):
        calls: list[str] = []
        with patch.object(runner_mod, "run_graph", self._fake_graph(fail_on=1, calls=calls)):
            report = asyncio.run(runner_mod.evaluate(full=True, save_cases=False))
        # 第一条抛异常，其余照跑完
        self.assertEqual(len(calls), len(GOLDEN_SET) + len(NEGATIVE_SET))
        self.assertEqual(len(report.errors), 1)
        self.assertIn("模拟的单条失败", report.errors[0])
        # 失败的那条不应混进统计；负样本是独立的一组
        self.assertEqual(len(report.retrieval), len(GOLDEN_SET) - 1)
        self.assertEqual(len(report.negative), len(NEGATIVE_SET))

    def test_errors_appear_in_summary(self):
        """失败样本必须出现在汇总里——悄悄少跑几条会让所有均值失去意义。"""
        with patch.object(runner_mod, "run_graph", self._fake_graph(fail_on=3)):
            report = asyncio.run(runner_mod.evaluate(full=True, save_cases=False))
        summary = report.summary()
        self.assertEqual(summary["n_errors"], 1)
        self.assertEqual(summary["n_cases"], len(GOLDEN_SET) - 1)

    def test_cases_jsonl_carries_answer_for_offline_recompute(self):
        """落盘明细必须带答案原文与证据上下文，否则口径改了只能重跑模型。"""
        with patch.object(runner_mod, "run_graph", self._fake_graph()):
            report = asyncio.run(runner_mod.evaluate(full=True, save_cases=False))
        with tempfile.TemporaryDirectory() as tmp:
            target = report.write_cases(out_dir=tmp)
            rows = [
                json.loads(line)
                for line in (Path(target) / "cases.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        self.assertEqual(len(rows), len(GOLDEN_SET))
        self.assertTrue(rows[0]["answer"])
        self.assertIn("PMID:37423117", rows[0]["evidence_contexts"])

    def test_summary_survives_all_refusals(self):
        """全拒答时忠实度分母为空，汇总不能崩（statistics.mean([]) 会抛异常）。"""
        report = runner_mod.EvalReport(mode="test", backend={})
        from src.eval.faithfulness import FaithfulnessMetrics

        report.faithful = [("q1", FaithfulnessMetrics(n_segments=1, n_cited=1, n_checkable=0))]
        summary = report.summary()
        self.assertNotIn("faithfulness", summary)
        self.assertEqual(summary["checkable_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
