"""工具层（强参数校验/错误二分）与评估指标测试。"""
from __future__ import annotations

import asyncio
import unittest

from pydantic import ValidationError

from src.eval.golden_set import GoldenCase
from src.eval.metrics import generation_metrics, retrieval_metrics
from src.tools.biomedical import FatalToolError, TrialQuery, dispatch


class TestToolValidation(unittest.TestCase):
    def test_valid_params(self):
        result = asyncio.run(dispatch("clinicaltrials_lookup", {"indication": "diabetes"}))
        self.assertIsInstance(result, list)

    def test_invalid_params_raise_fatal(self):
        """非法参数属不可恢复错误，必须立即失败而非重试。"""
        with self.assertRaises(FatalToolError):
            asyncio.run(dispatch("clinicaltrials_lookup", {"indication": "x"}))  # 太短

    def test_unknown_tool_raise_fatal(self):
        with self.assertRaises(FatalToolError):
            asyncio.run(dispatch("no_such_tool", {}))

    def test_phase_pattern(self):
        self.assertEqual(TrialQuery(indication="lung", phase="phase-3").phase, "phase-3")
        with self.assertRaises(ValidationError):
            TrialQuery(indication="lung", phase="phase-9")


class TestMetrics(unittest.TestCase):
    def setUp(self):
        # A 是必需（grade 2），B 只是佐证（grade 1）
        self.case = GoldenCase(
            question="q",
            grades={"A": 2, "B": 1},
            distractors=frozenset({"X"}),
        )

    def test_retrieval_metrics(self):
        m = retrieval_metrics(["X", "B", "A"], self.case, k=3)
        self.assertAlmostEqual(m.recall, 1.0)
        self.assertAlmostEqual(m.mrr, 1.0 / 2)  # 第一条相关 B 在 rank2
        self.assertAlmostEqual(m.precision, 2 / 3)

    def test_ndcg_rewards_putting_essential_evidence_first(self):
        """nDCG 存在的意义：二值指标下两种排法 Recall 都是 1，nDCG 必须能区分。"""
        good = retrieval_metrics(["A", "B", "X"], self.case, k=3)
        bad = retrieval_metrics(["B", "X", "A"], self.case, k=3)
        self.assertAlmostEqual(good.recall, bad.recall)
        self.assertGreater(good.ndcg, bad.ndcg)
        self.assertAlmostEqual(good.ndcg, 1.0, places=3)

    def test_essential_recall_is_stricter_than_recall(self):
        """只召回佐证 B、漏掉必需 A：Recall=0.5，但必需召回=0。"""
        m = retrieval_metrics(["B", "X"], self.case, k=3)
        self.assertAlmostEqual(m.recall, 0.5)
        self.assertAlmostEqual(m.essential_recall, 0.0)

    def test_chunk_ids_are_normalized_to_parents(self):
        """切分后检索返回 chunk id，必须归一成父文档再比对，否则指标直接归零。"""
        m = retrieval_metrics(["A#c0", "A#c1", "B#c2"], self.case, k=3)
        self.assertAlmostEqual(m.recall, 1.0)
        # 同一父文档的多个 chunk 不能重复计入 Precision
        self.assertAlmostEqual(m.precision, 2 / 2)

    def test_generation_metrics_detects_hallucinated_citation(self):
        m = generation_metrics(
            citation_ids=["A", "FAKE"],
            evidence_ids=["A", "X"],
            case=self.case,
            grounded=False,
        )
        self.assertAlmostEqual(m.citation_precision, 0.5)
        self.assertEqual(m.hallucinated_citations, ["FAKE"])
        self.assertAlmostEqual(m.distractor_leakage, 1.0)  # 干扰文档 X 泄漏进证据

    def test_generation_metrics_clean(self):
        m = generation_metrics(["A", "B"], ["A", "B"], self.case, grounded=True)
        self.assertEqual(m.citation_precision, 1.0)
        self.assertEqual(m.distractor_leakage, 0.0)
        self.assertTrue(m.grounded)

    def test_citation_support_rate_uses_claimed_count(self):
        """支持率的分母是模型"声称"的引用数：声称 4 条只通过 1 条，就是 0.25。"""
        m = generation_metrics(
            citation_ids=["A"],
            evidence_ids=["A", "B"],
            case=self.case,
            grounded=True,
            citation_claims=4,
        )
        self.assertAlmostEqual(m.citation_support_rate, 0.25)


if __name__ == "__main__":
    unittest.main()
