"""金标集：每条样本标注分级相关度。

设计原则（对应 JD 第 4 条"数据驱动的迭代"）：
- grades: doc_id -> 相关度。2 = 回答问题必需（缺了就答不全），1 = 佐证（有用但可替代）
- 用分级而不是二值：二值相关度只能算 Recall/Precision，算不了 nDCG，
  也就无法区分"把必需证据排第 1"和"排第 5"——而这正是重排要优化的目标。
- distractors: 主题相近但无关，专门检验重排是否会被语义近似带偏
- 用 doc_id 而非文本做判定，避免评估本身依赖 LLM 造成循环论证
- 覆盖四种数据域、缩写消歧、跨域干扰、单文档必答、方法学冷门问题

规模：50+ 条，dev / test 固定切分。test 不参与任何调参，只用于最终报告。
样本量从 12 提到 56 后，bootstrap 置信区间才具备区分能力；12 条时
Recall 的 95% 区间是 [0.75, 1.0]，任何两点差异都淹没在噪声里。

查询语言约定（踩过的坑）：
语料是英文，查询可以是中文，但**必须保留英文实体锚点**
（"mass spectrometry 质谱分析在血清蛋白定量中的应用" 而不是 "质谱在蛋白定量中的应用"）。
纯中文查询在 TF-IDF 下几乎必然全 miss —— 那时指标衡量的是跨语言能力，
不是检索质量，调参会被引导到错误方向。换 EMBEDDING_BACKEND=api 后可以放宽这条。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GoldenCase:
    question: str
    # doc_id -> 2（必需）/ 1（佐证）。父文档 id，不是 chunk id。
    grades: dict[str, int]
    distractors: frozenset[str] = field(default_factory=frozenset)
    note: str = ""
    split: str = "dev"

    @property
    def relevant(self) -> frozenset[str]:
        """grade >= 1 的全部文档，用于 Recall / MRR / Precision。"""
        return frozenset(d for d, g in self.grades.items() if g >= 1)

    @property
    def essential(self) -> frozenset[str]:
        """grade == 2 的必需文档，用于 nDCG 的增益与"必需证据命中率"。"""
        return frozenset(d for d, g in self.grades.items() if g >= 2)


# 固定留出的 holdout：按题型与数据域分散选取，避免全集中在同一主题。
# 这 12 条不参与任何阈值/权重/提示词调整。
_TEST_QUESTIONS = frozenset({
    "dapagliflozin 在慢性肾脏病的肾脏终点试验结果",
    "SGLT2 inhibitors 对 eGFR 斜率的影响",
    "SELECT 试验的主要终点和风险比",
    "osimertinib 一线治疗的 5 年随访总生存期",
    "C797S 突变的发生率",
    "high-efficacy therapy 对早期 multiple sclerosis 残疾进展的影响",
    "sNfL 的局限性和影响因素",
    "mass spectrometry 与 immunoassay 的检测通量对比",
    "signature peptide 方法的技术限制",
    "eGFR 下降在心衰与糖尿病肾病试验中的不同意义",
    "biomarker 在 MS 与心衰中的不同用途",
    "哪些研究是 randomized controlled trial",
})


def _case(question: str, grades: dict[str, int], distractors: tuple[str, ...] = (), note: str = "") -> GoldenCase:
    return GoldenCase(
        question=question,
        grades=dict(grades),
        distractors=frozenset(distractors),
        note=note,
        split="test" if question in _TEST_QUESTIONS else "dev",
    )


GOLDEN_SET: list[GoldenCase] = [
    # ============ A. SGLT2 / CKD / 心衰 ============
    _case(
        "SGLT2 inhibitors for type 2 diabetes and kidney outcomes?",
        {"PMID:37423117": 2, "NCT04925583": 2, "UMLS:C0011860": 1},
        ("PMID:39201884", "PMID:41001234"),
        "GLP-1 肾脏文献与 HFpEF 汇总是近似干扰，检验主题隔离",
    ),
    _case(
        "dapagliflozin 在慢性肾脏病的肾脏终点试验结果",
        {"NCT04925583": 2, "PMID:37423117": 1},
        ("PMID:41001234", "RPT-2025-0201"),
        "具体药物 + 终点，检验试验库与文献库的精确匹配",
    ),
    _case(
        "SGLT2 inhibitor 在射血分数保留的心衰中的获益",
        {"PMID:41001234": 2, "UMLS:C0020443": 1},
        ("NCT06112233", "PMID:37423117"),
        "HFpEF 是长文档，检验切分后仍能召回正确片段并回填父文档",
    ),
    _case(
        "HFpEF 的复合终点风险下降幅度是多少",
        {"PMID:41001234": 2, "UMLS:C0020443": 1},
        ("NCT06112233", "PMID:41002345"),
        "数值型问题，答案埋在长文档中段，切缝风险最高",
    ),
    _case(
        "SGLT2 inhibitors 对 eGFR 斜率的影响",
        {"PMID:41001234": 2, "PMID:37423117": 1, "NCT04925583": 1},
        ("RPT-2024-0912", "PMID:36100815"),
        "eGFR 与 EGFR 同形干扰的对照样本",
    ),
    _case(
        "diabetic nephropathy 的肾活检病理分级",
        {"RPT-2025-0201": 2, "UMLS:C0011860": 1},
        ("RPT-2024-1130", "PMID:37423117"),
        "病理报告域必答，检验非文献数据源不被忽略",
    ),
    _case(
        "Kimmelstiel-Wilson lesions 的病理意义",
        {"RPT-2025-0201": 2},
        ("RPT-2024-0912", "UMLS:C0026769"),
        "单文档必答 + 长报告深位细节，检验切分粒度是否够细",
    ),
    _case(
        "heart failure 有哪些亚型，分别用什么药",
        {"UMLS:C0020443": 2, "PMID:41001234": 1},
        ("NCT06112233", "PMID:41002345"),
        "图谱概念题：先靠 KG 定位亚型，再由文献补证据",
    ),
    _case(
        "dapagliflozin 10mg 对 composite renal endpoint 的相对风险降低",
        {"NCT04925583": 2, "PMID:37423117": 1},
        ("NCT05123410", "RPT-2025-0201"),
        "剂量 + 终点数值，检验精确匹配而非语义漂移",
    ),
    # ============ B. GLP-1 / semaglutide ============
    _case(
        "GLP-1 receptor agonist 的肾脏获益证据",
        {"PMID:39201884": 2, "UMLS:C0011860": 1},
        ("PMID:37423117", "NCT04925583"),
        "与 SGLT2 问题构成近邻干扰对，最容易互相串味",
    ),
    _case(
        "semaglutide 对肥胖相关肾病的白蛋白尿影响",
        {"NCT03877144": 2, "PMID:39201884": 1},
        ("PMID:36100815", "RPT-2024-1130"),
        "早期试验尚无结果，检验是否会拿其他药物证据顶替",
    ),
    _case(
        "semaglutide 在无糖尿病的肥胖人群中能否降低心血管事件",
        {"PMID:41002345": 2},
        ("PMID:37423117", "NCT04925583"),
        "SELECT 试验的核心结论，单文档必答",
    ),
    _case(
        "SELECT 试验的主要终点和风险比",
        {"PMID:41002345": 2},
        ("PMID:39201884", "NCT06112233"),
        "试验别名 + 具体数值，检验文档内细节召回",
    ),
    _case(
        "semaglutide 2.4mg 的胃肠道不良事件导致停药的比例",
        {"PMID:41002345": 2},
        ("PMID:36100815", "NCT06112233"),
        "不良事件数值，检验长文档中的安全性段落是否被召回",
    ),
    _case(
        "semaglutide 在 HFpEF 合并肥胖的 3 期试验设计",
        {"NCT06112233": 2, "PMID:41001234": 1},
        ("NCT04925583", "PMID:41002345"),
        "试验设计题：状态与终点，不能拿 HFpEF 汇总文献顶替",
    ),
    _case(
        "GLP-1 与 SGLT2 在糖尿病肾病的证据差异",
        {"PMID:39201884": 2, "PMID:37423117": 2, "UMLS:C0011860": 1},
        ("PMID:36100815", "RPT-2024-0912"),
        "双必需文档：跨域融合若只留一个域，这题必然掉召回",
    ),
    _case(
        "semaglutide 减重幅度的量化结果",
        {"PMID:41002345": 2, "NCT06112233": 1},
        ("PMID:39201884", "RPT-2025-0201"),
        "减重百分比，检验数值型答案",
    ),
    # ============ C. EGFR / NSCLC ============
    _case(
        "EGFR 突变非小细胞肺癌的一线治疗方案是什么？",
        {"PMID:36100815": 2, "NCT05123410": 1, "UMLS:C0006825": 1},
        ("PMID:37423117", "UMLS:C0011860", "NCT04925583"),
        "需同时命中文献、试验、KG 三个数据域；达格列净 CKD 试验是 eGFR/EGFR 词形干扰",
    ),
    _case(
        "osimertinib 一线治疗的 5 年随访总生存期",
        {"PMID:36100815": 2},
        ("NCT05123410", "PMID:41003456"),
        "具体中位 OS，单文档必答",
    ),
    _case(
        "osimertinib 联合化疗的 PFS 获益",
        {"NCT05123410": 2, "PMID:36100815": 1},
        ("NCT06223344", "PMID:41002345"),
        "联合方案 vs 单药，两个试验互为干扰",
    ),
    _case(
        "lung adenocarcinoma EGFR exon 19 deletion 术后病理特征",
        {"RPT-2024-0912": 2, "UMLS:C0006825": 1},
        ("PMID:37423117", "NCT04925583"),
        "病理报告域必答，检验非文献数据源不被忽略",
    ),
    _case(
        "osimertinib 耐药后最常见的旁路机制是什么",
        {"PMID:41003456": 2, "UMLS:C0006825": 1},
        ("PMID:36100815", "NCT05123410"),
        "耐药机制题，检验是否与一线疗效文献混淆",
    ),
    _case(
        "MET amplification 在 osimertinib 耐药中的比例和预后",
        {"PMID:41003456": 2},
        ("NCT06223344", "PMID:41004567"),
        "比例 + 预后双数值，长文档中段",
    ),
    _case(
        "C797S 突变的发生率",
        {"PMID:41003456": 2},
        ("UMLS:C0006825", "PMID:36100815"),
        "极短查询 + 单一数值，检验小 chunk 的检索优势",
    ),
    _case(
        "EGFR 突变 NSCLC 耐药后能否用 MET 抑制剂联合治疗",
        {"NCT06223344": 2, "PMID:41003456": 2},
        ("NCT05123410", "PMID:36100815"),
        "双必需：机制文献 + 在研试验，缺一不可",
    ),
    _case(
        "osimertinib 的常见不良反应和间质性肺病发生率",
        {"PMID:36100815": 2},
        ("NCT05123410", "PMID:41002345"),
        "安全性段落，检验长文档内的局部召回",
    ),
    _case(
        "EGFR 基因的常见激活突变类型",
        {"UMLS:C0006825": 2, "RPT-2024-0912": 1},
        ("PMID:41003456", "UMLS:C0026769"),
        "图谱概念题，病理报告作佐证",
    ),
    # ============ D. Multiple sclerosis ============
    _case(
        "MS 的诊断标准是什么？",
        {"PMID:38112009": 2, "UMLS:C0026769": 1, "RPT-2024-1130": 1},
        ("PMID:35581204", "UMLS:C0027506"),
        "MS 缩写消歧：质谱文献是刻意设置的歧义干扰",
    ),
    _case(
        "oligoclonal bands 在脑脊液中的诊断价值",
        {"PMID:38112009": 2, "UMLS:C0026769": 1, "RPT-2024-1130": 1},
        ("PMID:35581204", "NCT05123410"),
        "同一指标横跨指南、图谱、影像报告三域",
    ),
    _case(
        "brain MRI demyelination 的影像学表现",
        {"RPT-2024-1130": 2, "PMID:38112009": 1},
        ("RPT-2025-0202", "RPT-2024-0912"),
        "标注只收真正描述影像表现的报告；随访报告是干扰",
    ),
    _case(
        "high-efficacy therapy 对早期 multiple sclerosis 残疾进展的影响",
        {"PMID:40218776": 2, "UMLS:C0026769": 1},
        ("PMID:38112009", "NCT03877144"),
        "单文档必答，反映真实场景中最常见的一问一证",
    ),
    _case(
        "MS 随访 MRI 出现新强化病灶意味着什么",
        {"RPT-2025-0202": 2, "PMID:38112009": 1},
        ("RPT-2024-1130", "PMID:41004567"),
        "随访报告 vs 基线报告：同域近似干扰，最难区分的一对",
    ),
    _case(
        "serum neurofilament light chain 能否预测 MS 治疗反应",
        {"PMID:41004567": 2, "UMLS:C0026769": 1},
        ("PMID:40218776", "RPT-2025-0202"),
        "生物标志物题，检验与治疗试验的区分",
    ),
    _case(
        "sNfL 的局限性和影响因素",
        {"PMID:41004567": 2},
        ("PMID:38112009", "RPT-2025-0202"),
        "局限性通常写在文末，检验长文档尾部是否被切碎丢弃",
    ),
    _case(
        "McDonald 标准中空间多发和时间多发的判定依据",
        {"PMID:38112009": 2, "RPT-2025-0202": 1},
        ("PMID:35581204", "UMLS:C0027506"),
        "标准细节 + 随访报告佐证",
    ),
    _case(
        "disease-modifying therapy 在 MS 中的作用靶点",
        {"UMLS:C0026769": 2, "PMID:40218776": 1},
        ("PMID:41004567", "RPT-2024-1130"),
        "图谱概念题：DMT 是概念而非具体药名",
    ),
    # ============ E. 质谱 / 方法学 ============
    _case(
        "mass spectrometry 质谱分析在血清蛋白定量中的应用",
        {"PMID:35581204": 2, "UMLS:C0027506": 1},
        ("PMID:38112009", "UMLS:C0026769"),
        "冷门问题，检验低证据时不硬编",
    ),
    _case(
        "mass spectrometry 与 immunoassay 的检测通量对比",
        {"PMID:35581204": 2, "PMID:41005678": 2, "UMLS:C0027506": 1},
        ("PMID:38112009", "UMLS:C0026769"),
        "与方法学问题的对照样本，检验 MS 消歧方向是否反了过来",
    ),
    _case(
        "LC-MS/MS 治疗药物监测的方法学验证指标",
        {"PMID:41005678": 2, "UMLS:C0027506": 1},
        ("PMID:35581204", "NCT04925583"),
        "方法学验证术语（线性、精密度、回收率），检验专业词召回",
    ),
    _case(
        "monoclonal antibody 浓度检测中 immunoassay 的干扰来源",
        {"PMID:41005678": 2},
        ("PMID:35581204", "RPT-2025-0201"),
        "干扰机制题，两篇质谱文献互为干扰",
    ),
    _case(
        "signature peptide 方法的技术限制",
        {"PMID:41005678": 2},
        ("UMLS:C0027506", "PMID:35581204"),
        "专有术语 + 局限性段落",
    ),
    _case(
        "mass spectrometry 在临床检验中的 analytical specificity 优势",
        {"PMID:35581204": 2, "UMLS:C0027506": 1},
        ("PMID:41005678", "RPT-2025-0201"),
        "同域近邻：与 signature peptide 问题构成对照",
    ),
    # ============ F. 跨域 / 干扰陷阱 ============
    _case(
        "肥胖患者 heart failure 与 diabetic nephropathy 如何同时管理",
        {"PMID:41001234": 2, "NCT06112233": 2, "PMID:37423117": 1, "RPT-2025-0201": 1},
        ("PMID:36100815", "NCT05123410"),
        "跨三个数据域，检验融合阶段能否保留多源证据",
    ),
    _case(
        "eGFR 下降在心衰与糖尿病肾病试验中的不同意义",
        {"PMID:41001234": 2, "NCT04925583": 2, "RPT-2025-0201": 1},
        ("PMID:36100815", "RPT-2024-0912"),
        "同形词 eGFR 的跨主题对照，实体链接的关键样本",
    ),
    _case(
        "哪些证据等级最高的研究支持 SGLT2 用于心衰",
        {"PMID:41001234": 2, "UMLS:C0020443": 1},
        ("NCT06112233", "PMID:41002345"),
        "证据等级筛选，检验 evidence_level 字段是否进入重排",
    ),
    _case(
        "同一患者既有 EGFR 突变又有糖尿病肾病，证据如何区分",
        {"UMLS:C0006825": 2, "RPT-2025-0201": 2, "PMID:36100815": 1},
        ("NCT04925583", "RPT-2024-1130"),
        "两个完全无关主题的复合问题，检验不会互相串味",
    ),
    _case(
        "biomarker 在 MS 与心衰中的不同用途",
        {"PMID:41004567": 2, "UMLS:C0020443": 2, "PMID:38112009": 1},
        ("PMID:37423117", "RPT-2025-0202"),
        "跨主题概念对照，双必需 + 单佐证",
    ),
    # ============ G. 语料结构类 ============
    _case(
        "NCT 编号对应的试验状态与入组人数",
        {"NCT04925583": 2, "NCT05123410": 2, "NCT03877144": 1},
        ("NCT06112233", "NCT06223344"),
        "试验元数据题，检验结构化字段（状态/入组）是否可检索",
    ),
    _case(
        "systematic review 与 meta-analysis 在本语料中的证据等级",
        {"PMID:39201884": 2, "PMID:37423117": 2, "PMID:41001234": 2},
        ("PMID:35581204", "PMID:36100815"),
        "研究类型题，检验 study_type 字段参与检索的程度",
    ),
    _case(
        "哪些研究是 randomized controlled trial",
        {"PMID:40218776": 2, "PMID:41002345": 2, "PMID:36100815": 1},
        ("PMID:41003456", "RPT-2025-0201"),
        "研究设计筛选，三类研究类型的对照",
    ),
    # ============ H. 长指南文档（切分收益的唯一可验证场景）============
    # 这两篇是 4k+ 字符的结构化指南，整篇当检索单元时向量是"全文主题平均"，
    # 具体到某一节的查询与它的相似度会被稀释。切分后才可能把对应段落排到前面。
    _case(
        "HFpEF guideline 的 first-line pharmacotherapy 推荐有哪些",
        {"PMID:41006789": 2},
        ("PMID:41001234", "NCT06112233"),
        "长指南的药物治疗章节，验证切分后能定位到具体 section",
    ),
    _case(
        "HFpEF 合并 chronic kidney disease 时 SGLT2 inhibitor 如何调整",
        {"PMID:41006789": 2, "PMID:41001234": 1},
        ("RPT-2025-0201", "NCT04925583"),
        "跨章节检索：答案在共病管理段，不在药物推荐段",
    ),
    _case(
        "HFpEF 对 angiotensin receptor-neprilysin inhibitor 的推荐等级",
        {"PMID:41006789": 2},
        ("PMID:41001234", "PMID:41002345"),
        "否定性推荐（Class 3），最容易被「推荐药物」类文档顶替",
    ),
    _case(
        "MS 患者启动 disease-modifying therapy 后的 MRI follow-up 间隔",
        {"PMID:41007890": 2, "RPT-2025-0202": 1},
        ("RPT-2024-1130", "PMID:40218776"),
        "长指南的监测章节 + 随访报告佐证",
    ),
    _case(
        "MS 患者 pregnancy 期间如何调整 disease-modifying therapy",
        {"PMID:41007890": 2},
        ("PMID:40218776", "NCT03877144"),
        "长指南末尾的特殊人群章节，验证尾部内容没被切碎丢弃",
    ),
    _case(
        "oligoclonal bands 在 MS 诊断流程中的位置",
        {"PMID:41007890": 2, "PMID:38112009": 1, "RPT-2024-1130": 1},
        ("PMID:35581204", "UMLS:C0027506"),
        "同一主题横跨两篇指南 + 报告，验证多源而非单源",
    ),
]


def by_question(question: str) -> GoldenCase | None:
    q = question.strip().lower()
    for case in GOLDEN_SET:
        if case.question.lower() == q:
            return case
    return None
