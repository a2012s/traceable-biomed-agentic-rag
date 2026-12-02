"""切分、父子回填、跨源去重的单测。

切分默认关闭（见 config.py 的消融说明），所以这几条不能靠端到端测试覆盖，
必须直接测函数——否则实现会随重构悄悄坏掉，而没有任何信号。
"""
from __future__ import annotations

import unittest

from src.data.corpus import Document
from src.rag.chunking import chunk_document, chunk_text, parent_of
from src.rag.reranker import CrossEncoderReranker
from src.rag.retriever import HybridRetriever
from src.state import merge_evidences


def _doc(doc_id: str = "PMID:1", text: str = "", source: str = "literature") -> Document:
    return Document(doc_id=doc_id, source=source, title="t", text=text, url="")


LONG = (
    "Background: this section explains why the study was done and what gap it fills. "
    "Methods: we enrolled patients and measured outcomes over a long follow-up period. "
    "Results: the primary endpoint was met with a relative risk reduction of 39 percent. "
    "Adverse events were mostly mild and did not lead to discontinuation in most cases. "
    "Limitations: the trial was open label and enrolled few elderly participants. "
) * 3


class TestChunkText(unittest.TestCase):
    def test_short_text_is_not_split(self):
        """短文档不切分：为几条 KG 三元组造父子关系只是增加复杂度。"""
        self.assertEqual(chunk_text("short text", 320, 60), ["short text"])

    def test_long_text_splits_into_multiple_units(self):
        chunks = chunk_text(LONG, 200, 40)
        self.assertGreater(len(chunks), 1)
        # 每块都不应显著超过设定尺寸（装箱时允许整句溢出，但不应失控）
        self.assertTrue(all(len(c) <= 400 for c in chunks), [len(c) for c in chunks])

    def test_chunking_is_deterministic(self):
        """同一输入必须得到同一结果：否则索引重建后 doc_id 漂移，缓存键与评测口径全乱。"""
        self.assertEqual(chunk_text(LONG, 200, 40), chunk_text(LONG, 200, 40))

    def test_adjacent_chunks_overlap(self):
        """相邻块要有重叠，防止答案正好落在切缝上、两边都召不回来。"""
        chunks = chunk_text(LONG, 200, 60)
        self.assertGreater(len(chunks), 1)
        tail = chunks[0][-40:]
        self.assertIn(tail.split()[-1], chunks[1])

    def test_no_information_loss_on_join(self):
        """切分不能丢内容：把各块拼起来应覆盖原文的全部词。"""
        chunks = chunk_text(LONG, 200, 0)
        joined = " ".join(chunks).split()
        original = LONG.split()
        self.assertEqual(len(set(original) - set(joined)), 0)


class TestChunkDocument(unittest.TestCase):
    def test_ids_are_derived_and_parent_points_back(self):
        docs = chunk_document(_doc("PMID:9", LONG), 200, 40)
        self.assertGreater(len(docs), 1)
        self.assertEqual(docs[0].doc_id, "PMID:9#c0")
        self.assertEqual(docs[1].doc_id, "PMID:9#c1")
        self.assertTrue(all(d.parent_id == "PMID:9" for d in docs))
        self.assertEqual([d.chunk_index for d in docs], list(range(len(docs))))

    def test_short_document_keeps_empty_parent(self):
        docs = chunk_document(_doc("PMID:9", "tiny"), 200, 40)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].parent_id, "")

    def test_parent_of_strips_chunk_suffix(self):
        self.assertEqual(parent_of("PMID:9#c3"), "PMID:9")
        self.assertEqual(parent_of("PMID:9"), "PMID:9")


class TestParentContext(unittest.TestCase):
    """父窗口必须围绕命中句，而不是永远取父文档开头。"""

    def _retriever(self, text: str) -> HybridRetriever:
        doc = _doc("PMID:1", text)
        return HybridRetriever(docs=[doc], parents={"PMID:1": doc})

    def test_window_is_centred_on_anchor_not_document_head(self):
        head = "Scope and definitions. " * 40          # 前 880 字都是目录
        answer = "Recommendation 4: ARNI are not recommended for HFpEF (Class 3)."
        r = self._retriever(head + answer + " Tail sentence. " * 20)
        ctx = r.parent_context("PMID:1", answer, 300)
        self.assertIn("not recommended", ctx)
        self.assertNotEqual(ctx[:40], (head + answer)[:40])

    def test_short_document_returned_whole(self):
        r = self._retriever("short body")
        self.assertEqual(r.parent_context("PMID:1", "short", 300), "short body")

    def test_unknown_anchor_falls_back_to_head(self):
        r = self._retriever("a" * 500)
        self.assertEqual(r.parent_context("PMID:1", "not present", 100), "a" * 100)

    def test_unknown_parent_returns_empty(self):
        r = self._retriever("body")
        self.assertEqual(r.parent_context("missing", "x", 100), "")


class TestFuseParentDedup(unittest.TestCase):
    def _ev(self, chunk_id: str, parent_id: str, score: float, source: str = "literature") -> dict:
        return {
            "doc_id": chunk_id, "source": source, "title": "t", "snippet": "s", "url": "",
            "study_type": "", "evidence_level": "1", "score": score,
            "chunk_id": chunk_id, "parent_id": parent_id, "parent_text": "",
        }

    def test_sibling_chunks_collapse_to_one(self):
        """同一篇长文档的 3 个 chunk 不能占满证据窗口——否则等于只召回 1 篇。"""
        items = [
            self._ev("D1#c0", "D1", 0.9),
            self._ev("D1#c1", "D1", 0.88),
            self._ev("D1#c2", "D1", 0.86),
            self._ev("D2#c0", "D2", 0.8),
        ]
        fused = CrossEncoderReranker(top_k=5).fuse(items, top_k=8, margin=0.0, min_keep=1)
        parents = [e["parent_id"] for e in fused]
        self.assertEqual(len(parents), len(set(parents)))
        self.assertEqual(parents[0], "D1")  # 保留得分最高的那块


class TestMergeEvidencesKey(unittest.TestCase):
    def _ev(self, doc_id: str, source: str, score: float) -> dict:
        return {"doc_id": doc_id, "source": source, "score": score}

    def test_same_id_different_source_both_kept(self):
        """P2-2：同一个 ID 跨源复用（同一 PMID 同时进文献库与内部报告库）不能算重复。"""
        merged = merge_evidences([self._ev("X", "literature", 0.5)], [self._ev("X", "report", 0.4)])
        self.assertEqual(len(merged), 2)

    def test_same_id_same_source_keeps_higher_score(self):
        merged = merge_evidences([self._ev("X", "literature", 0.5)], [self._ev("X", "literature", 0.9)])
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["score"], 0.9)

    def test_malformed_items_are_skipped(self):
        merged = merge_evidences([], [{"no_doc_id": 1}, "not a dict"])
        self.assertEqual(merged, [])


if __name__ == "__main__":
    unittest.main()
