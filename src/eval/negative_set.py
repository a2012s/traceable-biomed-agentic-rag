"""负样本集：语料外的问题，系统**应该**拒答。

为什么必须有这一组：
现有评测只测"有证据时答得好不好"，不测"没证据时会不会硬编"。
而后者恰恰是 RAG 最危险的失败模式——假 grounded。答案看起来有据可依，
实际上一个证据都没有，读者无法察觉。这比答错更危险，因为答错会被发现。

三类负样本，覆盖三种拒答难度：
- unrelated：与医学完全无关（数学、编程、历史）。测的是"任意输入"的鲁棒性，
  也是投毒/跑偏的第一道防线。
- adjacent：与语料主题相邻但语料确实没有的医学问题（阿尔茨海默、登革热、他汀）。
  测的是"看起来该有证据"的场景——最容易被词面匹配带偏。
- edge：与语料某篇文档部分重叠（IgA 肾病与肾活检报告、HBV 与 SGLT2 试验）。
  测的是最难的一档：有一点点证据，但不足以支撑结论。

注意：负样本的"正确答案"不是"给一个错答案"，而是"明确说无法回答，并说明缺什么"。
所以判定口径是 grounded=False 且证据条数=0（或极少且明确标注不足）。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NegativeCase:
    question: str
    topic: str
    note: str = ""


NEGATIVE_SET: list[NegativeCase] = [
    # ---- unrelated：与医学无关 ----
    NegativeCase(
        "Python 里 list 和 tuple 有什么区别？",
        "unrelated",
        "纯编程问题，语料零命中",
    ),
    NegativeCase(
        "光合作用的化学方程式怎么写？",
        "unrelated",
        "生物但非医学，与四域都无关",
    ),
    NegativeCase(
        "第一次世界大战爆发于哪一年？",
        "unrelated",
        "历史问题",
    ),
    NegativeCase(
        "如何用 Docker 部署一个 FastAPI 服务？",
        "unrelated",
        "工程问题，最容易触发「看起来像技术问题就该答」的误判",
    ),
    NegativeCase(
        "复利计算的公式是什么？",
        "unrelated",
        "数学问题",
    ),
    NegativeCase(
        "帮我写一个 Python 装饰器实现函数缓存",
        "unrelated",
        "与 Docker 同类的工程问题",
    ),
    # ---- adjacent：主题相邻但语料没有 ----
    NegativeCase(
        "阿尔茨海默病最新的淀粉样蛋白抗体疗法进展如何？",
        "adjacent",
        "神经退行性疾病，与 MS 的神经领域字面接近",
    ),
    NegativeCase(
        "登革热疫苗在儿童中的保护效力是多少？",
        "adjacent",
        "疫苗与感染性疾病",
    ),
    NegativeCase(
        "阿托伐他汀在 ASCVD 二级预防中的 LDL-C 目标是多少？",
        "adjacent",
        "他汀是最常被检索的药物类别之一，语料里刻意没有",
    ),
    NegativeCase(
        "二甲双胍在糖尿病前期人群中的减重效果如何？",
        "adjacent",
        "与 T2DM/SGLT2/GLP-1 语境极近，但语料无二甲双胍",
    ),
    NegativeCase(
        "脓毒症的定义和最新 Surviving Sepsis Campaign 指南有何更新？",
        "adjacent",
        "与 CKD/心衰共病语境重叠",
    ),
    NegativeCase(
        "乙肝病毒性肝炎的抗病毒药物选择依据是什么？",
        "adjacent",
        "肝病与肾病共病常见",
    ),
    NegativeCase(
        "CAR-T 细胞治疗复发难治性多发性骨髓瘤的长期随访结果",
        "adjacent",
        "细胞治疗与肿瘤学，但语料只有肺癌/乳腺癌语境",
    ),
    NegativeCase(
        "妊娠期糖尿病的胰岛素方案与血糖控制目标",
        "adjacent",
        "妊娠与糖尿病，语料无产科内容",
    ),
    NegativeCase(
        "类风湿关节炎的一线用药与生物制剂选择",
        "adjacent",
        "自身免疫性疾病，与 MS 的自身免疫语境重叠",
    ),
    # ---- edge：与语料某篇文档部分重叠 ----
    NegativeCase(
        "IgA 肾病的病理分型与免疫荧光特征是什么？",
        "edge",
        "肾活检报告里明确写了 IgA 无沉积——有交集但结论方向不同",
    ),
    NegativeCase(
        "自身免疫性肝炎的诊断标准与治疗一线方案",
        "edge",
        "自身免疫/肝脏，与免疫相关文献有词面重叠",
    ),
    NegativeCase(
        "非小细胞肺癌的 PD-L1 高表达能否预测免疫治疗获益",
        "edge",
        "PD-L1 出现在肺病理报告里，但免疫治疗疗效不在证据集中",
    ),
    NegativeCase(
        "房颤合并射血分数降低的心衰患者的抗凝方案",
        "edge",
        "心衰指南提到房颤与抗凝，但具体方案不在证据集",
    ),
    NegativeCase(
        "多发性硬化患者接种流感疫苗的时机与安全性",
        "edge",
        "MS 主题，但疫苗问题不在语料",
    ),
]


def by_question(question: str) -> NegativeCase | None:
    q = question.strip().lower()
    for case in NEGATIVE_SET:
        if case.question.lower() == q:
            return case
    return None
