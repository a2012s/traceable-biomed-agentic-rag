"""状态机路由的单测。

为什么单独测这三个函数：
`after_critique` 有 5 个条件、3 个出口，是全项目最高风险的代码——走错一步
要么死循环烧 token，要么证据充足却拒答。它此前只有 2 条端到端问题间接覆盖，
token 预算分支与 route_to_agents 的 fallback 完全没有测试。

这些函数都是纯函数（输入 state → 输出下一个节点名），测起来最便宜，
收益也最高：任何一处路由改动都会立刻被锁住。
"""
from __future__ import annotations

import unittest

from src.agents import graph
from src.agents.graph import after_critique, route_after_review, route_to_agents


class _SettingsPatch:
    """临时改写 settings 上的单个字段，退出时恢复。

    `graph.settings` 是 lru_cache 的单例，直接改属性会污染同进程的其他测试，
    所以必须成对保存/恢复，而不是简单 monkeypatch。
    """

    def __init__(self, **overrides):
        self.overrides = overrides

    def __enter__(self):
        self._saved = {k: getattr(graph.settings, k) for k in self.overrides}
        for k, v in self.overrides.items():
            object.__setattr__(graph.settings, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self._saved.items():
            object.__setattr__(graph.settings, k, v)
        return False


class TestAfterCritique(unittest.TestCase):
    """五道闸的顺序就是优先级，必须逐条锁住。"""

    def test_grounded_goes_straight_to_generate(self):
        self.assertEqual(after_critique({"grounded": True}), "generate")

    def test_grounded_wins_even_when_budget_left(self):
        """证据已充分时不该因为"还能再检索"就多跑一轮。"""
        state = {"grounded": True, "reflection_count": 0, "token_usage": {"x": 1}}
        self.assertEqual(after_critique(state), "generate")

    def test_reflection_limit_stops_loop(self):
        with _SettingsPatch(max_reflections=2):
            state = {"grounded": False, "reflection_count": 2, "new_evidence_last_round": 5}
            self.assertEqual(after_critique(state), "generate")

    def test_token_budget_stops_before_reflection_limit(self):
        """预算是比轮次更早的闸：轮次还没用完，但钱已经烧完了。"""
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=1000, hitl_enabled=0):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {"orchestrator": 600, "generate": 500},
                "new_evidence_last_round": 3,
            }
            self.assertEqual(after_critique(state), "generate")

    def test_budget_sums_all_node_keys(self):
        """token_usage 是 reducer 累加的多键字典，必须求和而不是取某个键。

        单个键 400 都在预算内，但三个加起来 1200 已超 1000 —— 只看某一个键就会漏判。
        """
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=1000, hitl_enabled=0):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {"a": 400, "b": 400, "c": 400},
                "new_evidence_last_round": 3,
            }
            self.assertEqual(after_critique(state), "generate")

    def test_zero_new_evidence_stops_even_with_budget(self):
        """检索已枯竭时再跑一轮结果不变、成本翻倍，必须早停。"""
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=10**9, hitl_enabled=0):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {},
                "new_evidence_last_round": 0,
            }
            self.assertEqual(after_critique(state), "generate")

    def test_hitl_hands_over_only_after_auto_gates(self):
        """HITL 排在最后：已判定"该停"的请求不该再打断人。"""
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=10**9, hitl_enabled=1, hitl_max_reviews=1):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {},
                "new_evidence_last_round": 2,
                "review_count": 0,
            }
            self.assertEqual(after_critique(state), "review")

    def test_hitl_not_triggered_twice(self):
        """review_count 已达上限后回落成自动回流，不再弹第二次确认单。"""
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=10**9, hitl_enabled=1, hitl_max_reviews=1):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {},
                "new_evidence_last_round": 2,
                "review_count": 1,
            }
            self.assertEqual(after_critique(state), "rewrite_again")

    def test_hitl_disabled_falls_back_to_rewrite(self):
        with _SettingsPatch(max_reflections=99, max_tokens_per_request=10**9, hitl_enabled=0):
            state = {
                "grounded": False,
                "reflection_count": 0,
                "token_usage": {},
                "new_evidence_last_round": 2,
            }
            self.assertEqual(after_critique(state), "rewrite_again")


class TestRouteAfterReview(unittest.TestCase):
    def test_three_exits(self):
        self.assertEqual(route_after_review({"review_decision": "approve"}), "generate")
        self.assertEqual(route_after_review({"review_decision": "refine"}), "query_rewriter")
        self.assertEqual(route_after_review({"review_decision": "abort"}), "refuse")

    def test_missing_decision_defaults_to_approve(self):
        """状态里没有决定时不能默认 refine —— 那会白跑一轮检索与生成。"""
        self.assertEqual(route_after_review({}), "generate")


class TestRouteToAgents(unittest.TestCase):
    def test_dispatch_order_is_preserved(self):
        state = {"dispatch": ["kg", "literature"]}
        self.assertEqual(route_to_agents(state), ["kg", "literature"])

    def test_unknown_agent_names_are_filtered(self):
        """编排器（LLM）可能吐出白名单外的名字，必须过滤而不是让它崩在 add_node。"""
        state = {"dispatch": ["literature", "radiology", "kg"]}
        self.assertEqual(route_to_agents(state), ["literature", "kg"])

    def test_all_invalid_falls_back_to_literature(self):
        """全部非法时不能返回空列表 —— 空列表等于这一轮没有 agent 执行。"""
        self.assertEqual(route_to_agents({"dispatch": ["nope"]}), ["literature"])

    def test_empty_state_falls_back(self):
        self.assertEqual(route_to_agents({}), ["literature"])


class TestGraphWiring(unittest.TestCase):
    def test_every_conditional_edge_target_is_a_real_node(self):
        """条件边的出口名必须是已注册节点，否则运行期才 KeyError。

        注意 after_critique 返回 "review"，而边映射把它指到 "human_review" 节点——
        要检查的是映射的**目标**，不是条件函数的返回值。
        """
        app = graph.build_graph(verbose=False)
        nodes = set(app.get_graph().nodes)
        for name in ("generate", "rewrite_again", "human_review", "refuse", "query_rewriter"):
            self.assertIn(name, nodes, f"条件边出口 {name} 未注册为节点")

    def test_human_review_exists_as_graph_node(self):
        """HITL 必须是图上的真实节点，否则 interrupt 无处暂停。"""
        app = graph.build_graph(verbose=False)
        self.assertIn("human_review", set(app.get_graph().nodes))


if __name__ == "__main__":
    unittest.main()
