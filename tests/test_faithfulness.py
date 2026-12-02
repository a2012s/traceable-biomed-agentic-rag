"""逐段忠实度与拒答指标的测试。

这两个指标的价值全在口径上：口径错了测出来的就是噪声。
所以这里锁的不是"某个具体分数"，而是切分规则、分子分母的定义，
以及"哪些结论允许被核验"这条边界。
"""
from __future__ import annotations

import unittest

from src.eval.faithfulness import faithfulness, score_claim, split_claims
from src.eval.metrics import abstention_metrics, refusal_confusion


class TestSplitClaims(unittest.TestCase):
    def test_prose_style_tags_at_sentence_end(self):
        answer = ("OS was 38.6 months [PMID:1]. Rash and diarrhea were common [PMID:1]. "
                  "No head-to-head data [PMID:2].")
        claims = split_claims(answer)
        self.assertEqual(len(claims), 3)
        self.assertEqual(claims[0][1], ["PMID:1"])
        self.assertEqual(claims[2][1], ["PMID:2"])

    def test_list_style_tag_at_item_head(self):
        """列表式答案：标签在项首，项内正文还有句号。项内正文必须继承项首的出处。"""
        answer = ("检索到以下证据：\n"
                  "1. [PMID:a] 标题：First sentence. Second sentence.\n"
                  "2. [PMID:b] 标题：Another body.")
        claims = split_claims(answer)
        # 引言不算结论段；"1." "2." 是排版噪声
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0][1], ["PMID:a"])
        self.assertIn("Second sentence", claims[0][0])   # 项内正文并入同一条
        self.assertEqual(claims[1][1], ["PMID:b"])

    def test_answer_without_any_tag_is_one_untagged_claim(self):
        claims = split_claims("完全没有引用的答案。")
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0][1], [])

    def test_empty_answer(self):
        self.assertEqual(split_claims(""), [])

    def test_duplicate_tags_in_one_segment_deduped(self):
        claims = split_claims("同一条引用两次 [PMID:1] 并且再提一次 [PMID:1]。")
        self.assertEqual(claims[0][1], ["PMID:1"])

    def test_trailing_sentence_without_tag_is_untested_assertion(self):
        """散文式里最后一句没有标签（"以上均属证据不足"）不能继承上一句的出处。"""
        answer = "OS was 38.6 months [PMID:1]. 以上方面均属证据不足。"
        claims = split_claims(answer)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[1][1], [])

    def test_fused_chinese_sentences_split_without_whitespace(self):
        """真实模型（qwen-max）的中文答案里句号后经常没有空格——实测 56 条真实答案
        中 53 条是"……[NCT04925583]。因此……"的融合句。若切不开，真实结论会和
        证据缺口说明融进同一段，被 gap-statement 规则整段豁免出核验分母。"""
        answer = "风险降低 39%[NCT04925583]。因此上述结论成立。未提供置信区间。"
        claims = split_claims(answer)
        self.assertEqual(len(claims), 3)
        self.assertEqual(claims[0][1], ["NCT04925583"])
        self.assertEqual(claims[1][1], [])
        self.assertEqual(claims[2][1], [])

    def test_decimal_point_is_not_split_as_sentence_boundary(self):
        """ASCII 句号必须要求后跟空白才切，否则 38.6 / 3.6 会被切成半截数字。"""
        claims = split_claims("eGFR 下降 38.6% 或 3.6 个单位 [PMID:1]。")
        self.assertEqual(len(claims), 1)


class TestClaimScoring(unittest.TestCase):
    """单条结论段的核验规则。"""

    CONTEXTS = {
        "PMID:1": ("Osimertinib achieved a median overall survival of 38.6 months "
                   "in EGFR-mutant NSCLC."),
        "PMID:2": ("The trial enrolled 11404 patients; the primary endpoint was met "
                   "(HR 0.86, 95% CI 0.80-0.93)."),
    }

    def test_fully_supported_english_claim(self):
        s = score_claim("The median overall survival was 38.6 months [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertTrue(s.checkable)
        self.assertTrue(s.supported)
        self.assertEqual(s.numeric_fidelity, 1.0)
        self.assertAlmostEqual(s.term_coverage, 1.0)

    def test_fabricated_number_is_not_supported(self):
        """结论里的数字在证据里找不到 -> 不支撑。这是医学问答最致命的一类错误。"""
        s = score_claim("Median overall survival was 88.8 months [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertFalse(s.supported)
        self.assertEqual(s.numeric_fidelity, 0.0)
        self.assertIn("88.8", s.numeric_mismatch)

    def test_rounding_to_whole_number_is_tolerated(self):
        """38.6 写成 39 是四舍五入，不是编造，不能判负。"""
        s = score_claim("Median overall survival was 39 months [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)
        self.assertTrue(s.supported)

    def test_truncation_is_not_tolerated(self):
        """38.6 写成 38 是截断，与四舍五入不是一回事，判负。"""
        s = score_claim("Median overall survival was 38 months [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 0.0)

    def test_wrong_entity_is_not_supported(self):
        """证据讲 EGFR/L858R，结论讲 ALK——术语对不上不能算支撑。"""
        s = score_claim("ALK fusion patients reached 38.6 months survival [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertLess(s.term_coverage, 0.5)
        self.assertFalse(s.supported)

    def test_chinese_claim_is_checked_by_numbers_and_latin_terms(self):
        """中文结论只能靠数字和拉丁实词核验——这正是医学结论的事实载体。"""
        s = score_claim("中位总生存期（OS）为 38.6 个月 [PMID:1]", ["PMID:1"], self.CONTEXTS)
        self.assertTrue(s.checkable)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_pure_chinese_claim_against_english_evidence_is_not_checkable(self):
        """中文结论 vs 英文证据：语义层表层核不了。

        既不能算"不支撑"（那是把语言差当幻觉），也不能算"支撑"（那是白送分）。
        只能标为不可核验，不进分母。
        """
        s = score_claim("该药物可延长生存期 [PMID:1]", ["PMID:1"], self.CONTEXTS)
        self.assertFalse(s.checkable)

    def test_unknown_doc_id_is_not_checkable(self):
        """引用了不存在的文档：没有可比对的原文，不能判成"支撑"。"""
        s = score_claim("Survival was 38.6 months [PMID:missing]",
                        ["PMID:missing"], self.CONTEXTS)
        self.assertFalse(s.checkable)

    def test_document_identifier_is_not_counted_as_a_number(self):
        """正文里写的 "PMID:36100815" 是标识符，不是结论里的数字。"""
        s = score_claim("PMID:36100815 报告的中位总生存期为 38.6 个月 [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_evidence_level_is_not_counted_as_a_number(self):
        """prompt 的证据块带 "(literature, level 1)"，模型可能写"证据等级 1"——
        这个 1 是元数据，不能拿它去数字闸对账。"""
        s = score_claim("该结论来自证据等级 1 的随机对照试验 [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_list_index_is_not_counted_as_a_number(self):
        """段首序号 "1) 核心原则：…" 是排版，不是结论里的数字。"""
        s = score_claim("1) 核心原则：中位总生存期 38.6 个月 [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_chinese_evidence_level_is_not_counted_as_a_number(self):
        """模型写 "1 级证据" 时，这个 1 是元数据。"""
        s = score_claim("根据 1 级证据，中位总生存期 38.6 个月 [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_number_under_negation_is_exempt(self):
        """"未提供 HR、95% CI" 里�� 95 是被指出不存在，不是结论载荷。"""
        s = score_claim("证据未提供 HR、95% CI 等细节 [PMID:1]", ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 1.0)

    def test_negation_scope_ends_at_comma(self):
        """否定作用域到逗号为止：逗号后的数字仍要核验，否则模型能用否定词绕过数字闸。"""
        s = score_claim("证据未改善，实际中位总生存期为 88.8 个月 [PMID:1]",
                        ["PMID:1"], self.CONTEXTS)
        self.assertEqual(s.numeric_fidelity, 0.0)

    def test_digit_bearing_token_is_not_a_hard_term(self):
        """T2D 与 type 2 diabetes 是同一个概念，形态不同不该判成术语对不上。"""
        s = score_claim("达格列净 10 mg 在 T2D 合并 CKD 人群中降低 eGFR 下降 [PMID:2]",
                        ["PMID:2"], self.CONTEXTS)
        self.assertNotIn("t2d", s.missing_terms)

    def test_citation_tag_itself_is_not_counted_as_content(self):
        """标签是元数据，不能因为句子里有它就算"被证据支撑"。"""
        s = score_claim("[PMID:1]", ["PMID:1"], self.CONTEXTS)
        self.assertFalse(s.checkable)


class TestFaithfulness(unittest.TestCase):
    CONTEXTS = {
        "PMID:1": "Osimertinib achieved a median overall survival of 38.6 months.",
        "PMID:2": "The trial enrolled 11404 patients; the primary endpoint was met.",
    }

    def test_preamble_is_excluded_from_the_denominator(self):
        """引言（"检索到以下证据："）不是结论，不计入分母。"""
        answer = "检索到以下证据：\n[PMID:1] The median overall survival was 38.6 months [PMID:1]"
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_segments, 1)
        self.assertEqual(m.n_cited, 1)
        self.assertAlmostEqual(m.citation_coverage, 1.0)

    def test_untagged_trailing_claim_counts_against_citation_coverage(self):
        """没有出处的断言要计入 citation_coverage 的分母——它正是幻觉藏身处。"""
        answer = ("The median overall survival was 38.6 months [PMID:1]. "
                  "Rash was common in the first month.")
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_segments, 2)
        self.assertEqual(m.n_cited, 1)
        self.assertEqual(m.n_untagged, 1)
        self.assertAlmostEqual(m.citation_coverage, 0.5)

    def test_gap_statement_is_excluded_from_citation_denominator(self):
        """缺口说明（"以上均属证据不足"）不是断言，对"证据没说什么"本来就给不出
        引用——算进 citation 分母等于惩罚诚实行为。实测真实输出 109 条无出处段里
        47% 是这类。它必须被单独记录，而不进任何分母。"""
        answer = "The median overall survival was 38.6 months [PMID:1]. 以上均属证据不足。"
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_segments, 1)
        self.assertEqual(m.n_cited, 1)
        self.assertEqual(m.n_untagged, 0)
        self.assertAlmostEqual(m.citation_coverage, 1.0)
        self.assertEqual(len(m.gap_statements), 1)
        self.assertIn("证据不足", m.gap_statements[0])

    def test_cited_gap_statement_is_also_excluded(self):
        """挂了出处的缺口说明同样不进分母——它仍然不是从证据里取出的结论。"""
        answer = "Confidence intervals were not provided by the trial [PMID:1]."
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_segments, 0)
        self.assertEqual(m.n_cited, 0)
        self.assertEqual(len(m.gap_statements), 1)

    def test_untagged_claim_excluded_from_faithfulness_denominator(self):
        """无出处断言不计入忠实度分母——它由 citation_coverage 反映。"""
        answer = ("The median overall survival was 38.6 months [PMID:1]. "
                  "Rash was common in the first month.")
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_checkable, 1)
        self.assertAlmostEqual(m.faithfulness, 1.0)

    def test_unsupported_claim_is_listed(self):
        answer = "[PMID:1] The median overall survival was 88.8 months [PMID:1]"
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_cited, 1)
        self.assertEqual(m.n_supported, 0)
        self.assertTrue(m.unsupported)
        self.assertTrue(m.numeric_mismatch)

    def test_uncheckable_claims_are_reported_not_scored(self):
        answer = "[PMID:1] 该药物可延长生存期 [PMID:1]"
        m = faithfulness(answer, self.CONTEXTS)
        self.assertEqual(m.n_cited, 1)
        self.assertEqual(m.n_checkable, 0)
        self.assertEqual(m.n_supported, 0)
        self.assertTrue(m.uncheckable)

    def test_lexical_rate_is_the_upper_bound_of_strict_rate(self):
        """不含数字闸的口径一定不小于严格口径——两者之差即数字闸的敏感度。"""
        answer = ("[PMID:1] The median overall survival was 88.8 months [PMID:1]. "
                  "[PMID:2] The trial enrolled 11404 patients.")
        m = faithfulness(answer, self.CONTEXTS)
        self.assertGreaterEqual(m.supported_rate_lexical, m.faithfulness)

    def test_empty_answer_gives_zero_not_crash(self):
        m = faithfulness("", self.CONTEXTS)
        self.assertEqual(m.n_segments, 0)
        self.assertEqual(m.faithfulness, 0.0)


class TestAbstentionMetrics(unittest.TestCase):
    def test_clean_refusal_counts(self):
        cases = [
            ("q1", False, []),        # 干净拒答
            ("q2", False, ["D1"]),    # 带噪音拒答
            ("q3", True, ["D2"]),     # 假 grounded
        ]
        m = abstention_metrics(cases)
        self.assertEqual(m.n_cases, 3)
        self.assertEqual(m.refused, 2)
        self.assertEqual(m.clean_refusals, 1)
        self.assertEqual(m.with_noise, 1)
        self.assertEqual(m.false_grounded, ["q3"])
        self.assertIn("D1", m.noise_docs)

    def test_refusal_confusion_matrix(self):
        # 正样本：47 正常应答 + 9 过拒；负样本：20 正确拒答 + 0 假 grounded
        positive = [True] * 47 + [False] * 9
        negative = [False] * 20
        c = refusal_confusion(positive, negative)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (20, 9, 0, 47))
        self.assertAlmostEqual(c["abstention_recall"], 1.0)
        self.assertAlmostEqual(c["false_grounded_rate"], 0.0)
        self.assertAlmostEqual(c["over_refusal_rate"], 9 / 56, places=3)

    def test_false_grounded_is_the_dangerous_direction(self):
        """假 grounded 会拉低拒答召回率，但拒答精确率可能仍然很高——
        所以两个指标必须一起看，只报一个会漏掉最危险的失败。"""
        positive = [True] * 10
        negative = [False] * 9 + [True] * 1
        c = refusal_confusion(positive, negative)
        self.assertAlmostEqual(c["abstention_precision"], 1.0)
        self.assertAlmostEqual(c["abstention_recall"], 0.9)
        self.assertAlmostEqual(c["false_grounded_rate"], 0.1)


class TestWebPayload(unittest.TestCase):
    """演示页暴露的忠实度字段必须与批量评测同口径。"""

    STATE = {
        "question": "q",
        "answer": "中位总生存期 38.6 个月 [PMID:1]。以上均属证据不足。",
        "evidences": [{
            "doc_id": "PMID:1",
            "title": "Osimertinib 5-year follow-up",
            "parent_text": ("Osimertinib achieved a median overall survival of "
                            "38.6 months in EGFR-mutant NSCLC."),
            "source": "literature",
        }],
    }

    def test_payload_carries_faithfulness_fields(self):
        from web.server import _payload
        payload = _payload(self.STATE, "rid", 1.0)
        f = payload["faithfulness"]
        # 融合句被正确切开：前句带出处且可核验；"以上均属证据不足"是缺口说明，
        # 不进分母（见 faithfulness 决策五），所以 n_segments 只剩 1
        self.assertEqual(f["n_segments"], 1)
        self.assertEqual(f["n_cited"], 1)
        self.assertEqual(f["n_checkable"], 1)
        self.assertEqual(f["n_supported"], 1)
        self.assertAlmostEqual(f["faithfulness"], 1.0)

    def test_payload_survives_missing_evidence(self):
        """证据为空时不能崩——拒答路径也会走 _payload。"""
        from web.server import _payload
        payload = _payload({"answer": "没有证据的答案。"}, "rid", 1.0)
        self.assertEqual(payload["faithfulness"]["n_cited"], 0)


if __name__ == "__main__":
    unittest.main()
