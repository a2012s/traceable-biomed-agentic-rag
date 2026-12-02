"""逐句忠实度（claim-level faithfulness）：答案里的结论，证据撑不撑得住。

为什么需要这一层：
引用校验（quote 子串）只证明"模型引的那句话确实出自这篇文档"，
不证明"这句话和结论是一回事"。更不证明**没有没被引用的结论**——
模型完全可以写三段话、只给其中一段挂引用，另外两段是凭记忆补的。
这是 RAG 里最常见的幻觉形态：引用看起来合规，但答案不完整受支持。

所以这里测两件事：
1. citation_coverage —— 有多少结论段挂了出处（没挂 = 无出处的断言）
2. faithfulness      —— 挂了出处的结论段，其可核验内容是否真能在被引证据里找到

关键实现决策一：**按句子切分，再按标签位置决定归属**。
两种答案形态的标签位置完全不同：
- 散文式（真实模型）："... 38.6 个月 [PMID:36100815]。安全性方面 ... 3.6% [PMID:36100815]。"
  标签在**句尾**，指代前面那句结论。
- 列表式（mock 兜底）："1. [PMID:36100815] 标题：正文（多句）"
  标签在**项首**，统领整项正文。
先按固定规则切会错得很离谱：
- 按句子切 → 列表项的正文与标签被拆散，标签覆盖率实测腰斩到 0.238；
- 按标签切 → 散文式的结论文本全落在"第一个标签之前"，变成无出处断言。
所以规则是：句子自带标签 → 该句就是一条 claim；标签在句首 → 后续句子继承它的出处
（列表项正文）；标签在句尾 → 只管本句。第一个标签之前的无标签段落算引言，不计入分母。

关键实现决策二：**只核验"跨语言可比"的内容**。
这是本模块最容易被做错的地方。真实语料是英文摘要，真实模型的答案是中文，
此时"结论 vs 证据"的词表重叠几乎为零：
- 分词器把中文切成单字，而单字实词全部被丢弃 → 中文结论的可比词集为空；
- 剩下的英文/数字 token 覆盖率被中文骨架词稀释 → 实测覆盖率恒在 0.1 上下，
  测的是"语言差"而不是"模型幻觉"。
所以这里不拿全部词算覆盖率，而是只核验**跨语言可比的那部分事实载体**：
- **数字**：语言无关，医学结论的核心载荷。"38.6 个月" vs "88.8 个月"必须分得出来；
- **拉丁字母实词**：药名（osimertinib）、标准名（mcdonald）、基因名（EGFR/NSCLC）；
- **中文实词**：只有当被引证据本身是中文时才核验（按二元组匹配），
  否则排除在分母之外——跨语言的表层匹配测不出任何东西，硬算只会制造噪声。
排除掉的结论不静默丢弃，而是单独计成"不可表层核验"，让读者知道覆盖率的分母有多小。

关键实现决策三：**数字做硬闸，术语做覆盖**。
词覆盖率对数字几乎没有分辨力（"38.6" 和 "88.8" 只差一个 token，
在 5 个词的句子里只值 0.2），而医学问答里数字就是结论本身。
所以数字单独走一条确定性闸门：结论里的每个数字都必须能在被引证据里找到。
允许的误差只有一种——**证据值四舍五入到结论的精度**（模型常把 38.6 写成 39），
这不是放水，是把"表述精度差异"和"数值错误"分开。

关键实现决策四：**排版噪声与缩写形态不算证据**。
这一条是被真实模型的输出撞出来的——不修就会大面积误报"幻觉"：
- 段首序号 "1)"、证据等级 "1 级证据"：先剥掉再抽数字；
- 全大写缩写（NMOSD / DMT / OS）：证据写全称、结论写缩写是常态，
  形态差异不能算"术语对不上"，所以缩写不进覆盖率分母；
- 被否定作用域里的数字（"未提供 HR、95% CI"）：那是**被指出不存在**的数字，
  不是结论载荷。作用域到逗号或句末为止（顿号是并列，不终止），
  否则模型只要放个否定词就能绕过数字闸；
- 小节标题（"二、临床表现与首次事件的归类"）：是排版不是断言，不计入分母。

关键实现决策五：**证据缺口说明不是断言，也不进引用分母**。
"证据未提供 95% CI"这类句子是在如实报告证据的边界，不是从证据里取出的结论。
它对"证据没说什么"本来就给不出引用——把它算进 citation_coverage 的分母，
等于惩罚诚实行为。实测真实模型输出的 109 条无出处段里 47% 是这类说明；
若不分类，带出处率会被凭空压低约 10 个百分点。所以缺口说明无论挂没挂出处，
都不进任何分母，单独记入 `gap_statements` 供人工审阅——不隐藏，也不计分。
代价：一句里既有真实数值又有缺口说明时（"HR 0.86，但未提供 95% CI"），
整句会被豁免出核验——实测中这类混合句罕见，缺口说明基本是独立句子。

口径选择：**确定性规则，不用 LLM 打分**。
LLM-as-judge 的忠实度更准，但不可复现、每次跑分数会漂，且要额外花钱；
本项目的评测原则是"全部确定性可复现"。代价是覆盖面比 LLM judge 粗，
收益是任何一次改动前后的差异都是可信的。

已知局限：
- 跨语言的**语义蕴含**核不了。"证实"和"支持"这类改写会被判为术语不匹配。
  要覆盖这一层需要 NLI 模型或 LLM judge，本项目刻意不做（不可复现）。
- 中文结论的语义部分（"可延长生存期"这类没有数字也没有英文实词的判断）不可表层核验，
  会被计入"不可核验"而不进分母。
- 模型做了**算术推导**时（如由 HR 0.86 推出"风险降低 14%"），
  推导值不在证据里 → 数字闸门会判为不支撑。这是已知偏差，方向是"偏严"。
  报告里同时给出 `supported_rate_lexical`（不含数字闸门），
  两个数的差就是数字闸门带来的敏感度，读者可自行判断。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# 引用标签：[PMID:36100815] / [UMLS:C0006825] / [NCT05123410]
CITE_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9:\-_.]{1,60})\]")
# 句界：中文全角句末标点（。！？）无条件切分，ASCII 句末标点（.!?）要求后跟空白，
# 外加换行。
# 为什么全角可以无条件切、ASCII 不行：
# - 真实模型（qwen-max）的中文答案里句号后经常**没有空格**——实测 56 条答案中 53 条
#   是"……[NCT04925583]。因此……"这种融合句。若要求句号后有空白，多个结论会被
#   融进同一段，而融合段里只要出现一个"未提供/证据不足"，整段（含真实结论）都会被
#   gap-statement 规则豁免出核验分母——真实结论就此逃过数字闸。
# - 全角句号（。）不参与小数表示，无条件切是安全的；ASCII 句号是小数点
#   （"38.6"）和缩写点（"U.S."）的常态，必须要求后跟空白才切。
SENTENCE_RE = re.compile(r"(?<=[。！？])\s*|(?<=[.!?])\s+|\n+")
# 纯列表标记行："1." "2." "-" "•" —— 是排版噪声，不是结论段
LIST_MARKER_RE = re.compile(r"^[\d\-\*•\.\s]+$")
# 数字：含小数与千分位。"38.6" "3.6%" "11,404" "0.80"
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
# 文档标识符：结论里常出现 "PMID:36100815"（无方括号形式），它不是结论内容。
# 要求后面必须跟数字，否则 "NCT trial" 这类正常短语会被误删。
ID_LIKE_RE = re.compile(
    r"\b(?:PMID|NCT|UMLS|UMORPH|CFDA|ORCID|DOI)\s*[:：]?\s*[A-Za-z0-9\-]*\d[A-Za-z0-9\-]*",
    re.IGNORECASE,
)
# 证据等级：prompt 的证据块头部带着 "(literature, level 1)"，模型可能写"证据等级 1"
# 或"1 级证据"。这个"1"是元数据不是结论内容，不能拿它去数字闸里对账。
LEVEL_RE = re.compile(r"(?:level|等级|证据等级)\s*[:：]?\s*\d+", re.IGNORECASE)
LEVEL_REV_RE = re.compile(r"\d+\s*级(?:证据)?")
# 段首列表序号："1) 核心原则：…" "2. 临床线索：…"。序号不是结论里的数字。
LIST_INDEX_RE = re.compile(r"^\s*[\(\[]?\d{1,2}[\)\]）\.、]\s*")
# 否定词：模型在"证据不足说明"里会提到缺失的数字——"未提供 HR、95% CI"。
# 那些数字是"被指出不存在"，不是结论载荷，不能拿去核验。
NEGATION_RE = re.compile(
    r"未提供|未给出|未报告|未提及|未说明|未发现|未见|未包含|未涉及|未列出|未披露|未涵盖|"
    r"没有提供|没有给出|没有报告|并未|缺乏|缺失|不明确|不可得|无从|"
    r"not provided|were provided|not reported|not addressed|not supplied|"
    r"no confidence|lack of"
)
# 回指否定："未提供上述统计量" —— 否定词在后面，指的是前面列举过的那一批。
# 作用域要往前扩到句首，否则前面枚举里的数字（95% 置信区间）会被误判成编造。
BACKREF_RE = re.compile(r"上述|前述|以上|这些|该|此")
# 整句边界（与"作用域终止符"不同：这里只看句末，逗号不终止回指作用域）
SENTENCE_BREAK_RE = re.compile(r"[。！？!?\n]")
# 证据缺口说明：这一段在讲"证据里没有什么"，而不是在讲从证据里取到的结论。
# 它的词汇（confidence interval / event rates / 置信区间）天然不在证据里，
# 拿它做"术语对不上"的判定是误伤——实测真实模型输出里，这类段占被判不支撑段的 40%。
# 所以它不进忠实度分母，但单独列出，不隐藏。
GAP_STATEMENT_RE = re.compile(
    r"未提供|未给出|未报告|未提及|未说明|未发现|未见|未包含|未涉及|未列出|未披露|未涵盖|"
    r"没有提供|没有给出|没有报告|缺乏|缺失|不明确|不可得|证据不足|不足以|无法给出|"
    r"not provided|were provided|not reported|not addressed|not supplied|"
    r"no confidence|lack of|evidence gaps",
    re.IGNORECASE,
)
# 否定作用域的终止符：句末与逗号。顿号不算——"未提供 HR、95% CI"里顿号是并列的。
SCOPE_BREAK_RE = re.compile(r"[。！？，,;；]")
# 拉丁字母词元：L858R / egfr / osimertinib
LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
# 缩写：全大写字母词（OS / HR / CI / MS / DMT / NMOSD / NSCLC / EGFR）。
# 缩写**不参与覆盖率**——同一概念换个写法很常见（证据写 "neuromyelitis optica spectrum
# disorders"、结论写 "NMOSD"），把形态差异当成"术语对不上"属于误伤。
# 含数字的词元（L858R / T2D）同样不算硬实词：数字部分会走数字闸核对，
# 形态本身（T2D vs type 2 diabetes）不该算作术语对不上。
ACRONYM_RE = re.compile(r"^[A-Z]{2,}$")
# 中文小节标题："二、临床表现与首次事件的归类"
HEADING_NUM_RE = re.compile(r"^[（(]?[一二三四五六七八九十百]+[）)、.．]")
# 中文字数上限：超过这个长度的无标签行更可能是断言而不是标题
HEADING_MAX_LEN = 30
# 中文字符串
CJK_RE = re.compile(r"[一-鿿]+")

# 结论里出现但不承担事实的英文功能词。
# 与 utils.text.STOPWORDS 分开维护：那边是"查询 vs 文档"的匹配，
# 这边是"结论 vs 证据"的核验，任务不同——这里要保留否定词（not/no），
# 因为否定翻转是医学幻觉里最致命的一类，不能当噪声丢掉。
CLAIM_STOPWORDS = frozenset({
    "was", "were", "been", "being", "has", "had", "have", "and", "the", "for",
    "with", "that", "this", "these", "those", "from", "than", "then", "there",
    "their", "its", "but", "you", "your", "can", "could", "would", "should",
    "may", "might", "must", "also", "such", "per", "via", "among", "during",
    "both", "each", "some", "any", "all", "other", "because", "which", "what",
    "when", "while", "after", "before", "over", "under", "into", "about",
    "reported", "reports", "shows", "showed", "found", "based",
    "included", "including", "compared", "whereas", "however", "thus",
})


@dataclass
class ClaimScore:
    """单条结论段的核验结果。"""

    segment: str
    doc_ids: list[str]
    term_threshold: float = 0.5   # 术语覆盖率门槛，低于此值算不被支撑
    checkable: bool = False        # 是否含可比内容（数字 / 拉丁实词 / 同语种中文）
    is_gap_statement: bool = False # 是不是"证据缺口说明"（见下）
    numeric_fidelity: float = 1.0  # 数字命中比例
    term_coverage: float = 1.0     # 拉丁实词命中比例
    numeric_mismatch: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)

    @property
    def supported(self) -> bool:
        """严格判定：数字全对 + 术语覆盖达标。"""
        return (
            self.checkable
            and self.numeric_fidelity >= 1.0
            and self.term_coverage >= self.term_threshold
        )

    @property
    def supported_lexical(self) -> bool:
        """不含数字闸的判定：只看术语覆盖。用于展示数字闸的敏感度。"""
        return self.checkable and self.term_coverage >= self.term_threshold


@dataclass
class FaithfulnessMetrics:
    n_segments: int = 0          # 结论段总数（引言、标题与缺口说明均已排除）
    n_cited: int = 0             # 挂了出处的段数
    n_checkable: int = 0         # 其中含可比内容、可被核验的段数
    n_supported: int = 0         # 通过全部闸门的段数
    n_supported_lexical: int = 0 # 仅通过术语闸的段数（不含数字闸）
    n_headings: int = 0          # 被剔除的排版标题数（小节标题）
    mean_term_coverage: float = 0.0
    mean_numeric_fidelity: float = 0.0
    unsupported: list[str] = field(default_factory=list)
    numeric_mismatch: list[str] = field(default_factory=list)
    uncheckable: list[str] = field(default_factory=list)
    untagged: list[str] = field(default_factory=list)
    # 证据缺口说明：不是结论，不进任何分母；单独列出供人工审阅，不隐藏也不计分
    gap_statements: list[str] = field(default_factory=list)

    @property
    def n_untagged(self) -> int:
        """没有出处的断言段数——这些是"看起来像结论但查无出处"的部分。"""
        return self.n_segments - self.n_cited

    @property
    def citation_coverage(self) -> float:
        return self.n_cited / self.n_segments if self.n_segments else 0.0

    @property
    def faithfulness(self) -> float:
        """忠实度：可核验的结论段里，完全被证据支撑的比例。"""
        return self.n_supported / self.n_checkable if self.n_checkable else 0.0

    @property
    def supported_rate_lexical(self) -> float:
        return self.n_supported_lexical / self.n_checkable if self.n_checkable else 0.0

    def as_dict(self) -> dict:
        return {
            "n_segments": self.n_segments,
            "n_cited": self.n_cited,
            "n_untagged": self.n_untagged,
            "n_checkable": self.n_checkable,
            "n_headings": self.n_headings,
            "citation_coverage": round(self.citation_coverage, 3),
            "faithfulness": round(self.faithfulness, 3),
            "supported_rate_lexical": round(self.supported_rate_lexical, 3),
            "mean_term_coverage": round(self.mean_term_coverage, 3),
            "mean_numeric_fidelity": round(self.mean_numeric_fidelity, 3),
            "checkable_rate": round(self.n_checkable / self.n_cited, 3) if self.n_cited else 0.0,
            "unsupported": self.unsupported,
            "numeric_mismatch": self.numeric_mismatch,
            "untagged": self.untagged,
            "gap_statements": self.gap_statements,
        }


def _is_prefix_tagged(sentence: str) -> bool:
    """这句的标签是否在**开头**（列表项风格，统领后续句子）而非结尾。

    判定：标签之前若只剩列表编号（"1." "•"）之类排版噪声，就是前缀标签。
    """
    for match in CITE_RE.finditer(sentence):
        prefix = sentence[: match.start()].strip()
        if not prefix or LIST_MARKER_RE.match(prefix):
            return True
    return False


def _is_heading(sentence: str, next_is_cited: bool) -> bool:
    """这句是无出处的排版标题（小节标题），而不是一条待核验的断言。

    真实模型的答案常带小节结构：
        二、临床表现与首次事件的归类（成人共识）
        - 典型表现包括单侧视神经炎……[PMID:41007890]
    标题既没有出处也没有句末标点，把它算进"无出处断言"会凭空压低 citation_coverage。

    判定要保守，否则会误删真正的无出处断言：
    - 必须没有引用标签（有标签的一定是结论）
    - 中文小节序号，或短（≤30 字）且无句末标点
    - 下一句有引用（说明它在统领一个列表）
    """
    if CITE_RE.search(sentence):
        return False
    if len(sentence) > HEADING_MAX_LEN:
        return False
    if sentence.rstrip().endswith(("。", ".", "！", "!", "？", "?", "；", ";", ":")):
        return False
    if HEADING_NUM_RE.match(sentence.strip()):
        return True
    return next_is_cited


def _split(answer: str) -> list[dict]:
    """把答案切成段，标出每段是结论还是排版标题。"""
    if not answer or not answer.strip():
        return []
    sentences = [s.strip() for s in SENTENCE_RE.split(answer) if s.strip()]

    claims: list[dict] = []
    for sentence in sentences:
        if LIST_MARKER_RE.match(sentence):
            continue
        tags: list[str] = []
        for tag in CITE_RE.findall(sentence):
            if tag not in tags:
                tags.append(tag)
        if tags:
            claims.append({
                "text": sentence,
                "tags": tags,
                "prefix": _is_prefix_tagged(sentence),
                "kind": "claim",
            })
        elif claims and claims[-1]["prefix"]:
            # 列表项正文的后续句子：继承上一条的出处
            claims[-1]["text"] += " " + sentence
        else:
            claims.append({"text": sentence, "tags": [], "prefix": False, "kind": "claim"})

    # 小节标题：并回前一条（它没有出处，是结构噪声）
    for i, item in enumerate(claims):
        if item["tags"]:
            continue
        next_is_cited = any(c["tags"] for c in claims[i + 1 : i + 2])
        if _is_heading(item["text"], next_is_cited):
            item["kind"] = "heading"

    # 引言（第一个标签之前）不计入分母：它是"检索到以下证据："这种引导语，不是结论
    first_cited = next((i for i, c in enumerate(claims) if c["tags"]), None)
    if first_cited is not None:
        claims = claims[first_cited:]
    return claims


def split_claims(answer: str) -> list[tuple[str, list[str]]]:
    """把答案切成结论段，返回 [(段文本, 该段的 doc_id 列表)]。

    规则：
    - 按句子切；纯列表标记行（"1."）是排版噪声，跳过；
    - 句子自带标签 → 该句是一条 claim，标签在句首则后续句子继承它的出处；
    - 无标签且前一句是前缀标签 → 并入前一条 claim（列表项正文）；
    - 无出处的排版标题（小节标题）剔除，不计入分母；
    - 第一个标签之前的无标签段落算引言，不计入分母。
    """
    return [
        (c["text"], c["tags"]) for c in _split(answer) if c["kind"] == "claim"
    ]


def _strip_metadata(text: str) -> str:
    """去掉引用标签、文档标识符、证据等级与列表序号——它们是元数据，不是结论内容。"""
    text = CITE_RE.sub(" ", text)
    text = ID_LIKE_RE.sub(" ", text)
    text = LEVEL_RE.sub(" ", text)
    text = LEVEL_REV_RE.sub(" ", text)
    return LIST_INDEX_RE.sub(" ", text)


def _exempt_number_positions(body: str) -> set[int]:
    """被否定作用域覆盖的数字下标集合。

    否定作用域从否定词开始，到下一个句末或逗号为止（顿号是并列，不终止作用域）：
    - "未提供 HR、95% CI" → 95 在被否定的枚举里，豁免；
    - "未改善，OS 为 88.8 个月" → 逗号截断作用域，88.8 仍要核验。

    没有这条规则，"证据未提供 95% CI"这种**如实说明缺口**的句子会被判成数值幻觉。

    回指否定（"未提供上述统计量"）的否定词在后面，指的是前面列举的那一批，
    作用域往前扩到句首——中文里这种"后置总括"很常见。
    """
    markers = []
    for match in NEGATION_RE.finditer(body):
        tail = body[match.end() : match.end() + 12]
        markers.append((match.end(), bool(BACKREF_RE.search(tail))))
    if not markers:
        return set()
    exempt: set[int] = set()
    for index, match in enumerate(NUM_RE.finditer(body)):
        start = match.start()
        prior = [m for m in markers if m[0] <= start]
        if not prior:
            continue
        marker_end, backref = prior[-1]
        if backref:
            # 回指：否定词与数字在同一句内即可（逗号不断作用域）
            if not SENTENCE_BREAK_RE.search(body[marker_end:start]):
                exempt.add(index)
            continue
        gap = body[marker_end:start]
        if not SCOPE_BREAK_RE.search(gap):
            exempt.add(index)
    return exempt


def _latin_terms(text: str) -> tuple[set[str], set[str]]:
    """抽取结论里的拉丁实词与缩写，返回 (硬实词, 缩写)。

    硬实词：长度 ≥3 的纯字母普通词（osimertinib、mcdonald、egfr）。
    缩写：纯大写字母 2-3 个（OS / HR / MS / DMT）。缩写**不参与覆盖率**——
    同一概念换个写法很常见，把它当"术语对不上"的证据属于误伤。
    含数字的词元（L858R / T2D）也不算硬实词：它们的数字部分会走数字闸核对，
    而形态本身（T2D vs type 2 diabetes）不该算作术语对不上。
    """
    hard: set[str] = set()
    acronyms: set[str] = set()
    for match in LATIN_RE.finditer(text):
        raw = match.group(0)
        low = raw.lower()
        if any(ch.isdigit() for ch in raw):
            continue
        if ACRONYM_RE.match(raw):
            acronyms.add(low)
            continue
        if len(low) < 3 or low in CLAIM_STOPWORDS:
            continue
        hard.add(low)
    return hard, acronyms


def _cjk_bigrams(text: str) -> set[str]:
    """中文按二元组切。

    单字歧义太大（"生"/"存" 单独毫无意义），二元组是最小可用的中文实词近似。
    """
    out: set[str] = set()
    for run in CJK_RE.findall(text):
        for i in range(len(run) - 1):
            out.add(run[i : i + 2])
    return out


def _numbers(text: str) -> list[tuple[float, int, int]]:
    """抽取数字，返回 [(数值, 小数位数, 起始位置)]。位置用于否定作用域豁免。

    紧邻字母的数字段不算数字：基因/突变名（G719X、T790M、C797S、L858R）里的数字
    是标识符的一部分，不是统计量。误抽会让"证据里没有 719"这种话成立——
    数字闸抓的应该是编造的数值，不是实体名。
    """
    out: list[tuple[float, int, int]] = []
    for match in NUM_RE.finditer(text):
        before = text[match.start() - 1] if match.start() > 0 else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if before.isalpha() or after.isalpha():
            continue
        raw = match.group(0).replace(",", "")
        if not raw or raw.count(".") > 1:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        try:
            out.append((float(raw), decimals, match.start()))
        except ValueError:
            continue
    return out


def _number_found(value: float, decimals: int, candidates: list[tuple]) -> bool:
    """结论里的数字能否在被引证据里找到。

    允许的唯一误差：证据值四舍五入到**结论自己的精度**后相等。
    38.6 → 39（模型取整）算命中；38.6 → 88.8（编造）不算。
    """
    for candidate in candidates:
        if abs(candidate[0] - value) < 1e-9:
            return True
        if round(candidate[0], decimals) == value:
            return True
    return False


def score_claim(
    segment: str,
    doc_ids: list[str],
    contexts: dict[str, str],
    term_threshold: float = 0.5,
) -> ClaimScore:
    """核验单条结论段。

    contexts: doc_id -> 该证据的原文（标题 + 父窗口正文）。
    只用被引文档自己的原文做对照——这才是"出处"的定义。
    """
    score = ClaimScore(
        segment=segment, doc_ids=list(doc_ids), term_threshold=term_threshold
    )
    body = _strip_metadata(segment)
    score.is_gap_statement = bool(GAP_STATEMENT_RE.search(body))

    evidence_text = " ".join(contexts.get(d, "") for d in doc_ids)
    if not evidence_text.strip():
        return score

    evidence_numbers = _numbers(evidence_text)
    evidence_hard, evidence_acronyms = _latin_terms(evidence_text)

    raw_claim_numbers = _numbers(body)
    exempt = _exempt_number_positions(body)
    claim_numbers = [
        (value, decimals)
        for index, (value, decimals, _) in enumerate(raw_claim_numbers)
        if index not in exempt
    ]
    claim_hard, claim_acronyms = _latin_terms(body)
    claim_cjk = _cjk_bigrams(body)

    # 中文只在证据本身是中文时才可比——跨语言的表层匹配测不出语义，
    # 把中文算进分母只会把"语言差"报成"幻觉"。
    if not CJK_RE.search(evidence_text):
        claim_cjk = set()

    claim_surface = claim_hard | claim_cjk
    evidence_surface = evidence_hard
    if claim_cjk:
        evidence_surface = evidence_surface | _cjk_bigrams(evidence_text)

    # 缩写不参与覆盖率：模型换一种缩写写法很常见，
    # 把"证据写全称、结论写缩写"判成术语对不上是误伤。
    # 缩写只用于判断"这段结论有没有可比内容"。
    has_comparable = bool(claim_numbers or claim_hard or claim_cjk)
    if not has_comparable and claim_acronyms:
        # 只有缩写、没有可核验的实词或数字：缩写形态不足以判定对错，
        # 除非它本身就在证据里出现。
        matched_acronyms = claim_acronyms & evidence_acronyms
        has_comparable = bool(matched_acronyms)
        if matched_acronyms:
            claim_surface = matched_acronyms
            evidence_surface = evidence_acronyms

    total_checks = len(claim_numbers) + len(claim_surface)
    score.checkable = total_checks > 0
    if not score.checkable:
        return score

    if claim_numbers:
        hits = sum(
            1 for value, dec in claim_numbers
            if _number_found(value, dec, evidence_numbers)
        )
        score.numeric_fidelity = hits / len(claim_numbers)
        if hits < len(claim_numbers):
            for value, dec in claim_numbers:
                if not _number_found(value, dec, evidence_numbers):
                    score.numeric_mismatch.append(_format_number(value, dec))

    if claim_surface:
        hits = len(claim_surface & evidence_surface)
        score.term_coverage = hits / len(claim_surface)
        if hits < len(claim_surface):
            score.missing_terms = sorted(claim_surface - evidence_surface)
    return score


def _format_number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}" if decimals else str(int(value))
    return text


def faithfulness(
    answer: str,
    contexts: dict[str, str],
    term_threshold: float = 0.5,
) -> FaithfulnessMetrics:
    """逐段忠实度。

    contexts: doc_id -> 该证据的原文（parent_text 或 snippet）。
    term_threshold: 术语覆盖率低于此值算"不被支撑"。
    """
    claims = _split(answer)
    metrics = FaithfulnessMetrics(n_segments=0)
    metrics.n_headings = sum(1 for c in claims if c["kind"] == "heading")
    claim_rows = [c for c in claims if c["kind"] == "claim"]
    # 缺口说明（cited 与否都一样）不是结论段：不进 n_segments，
    # 也就不进 citation_coverage 的分母。见"关键实现决策五"。
    content_rows = []
    for item in claim_rows:
        if GAP_STATEMENT_RE.search(_strip_metadata(item["text"])):
            metrics.gap_statements.append(item["text"][:160])
        else:
            content_rows.append(item)
    metrics.n_segments = len(content_rows)
    if not content_rows:
        return metrics

    term_coverages: list[float] = []
    numeric_fidelities: list[float] = []
    for item in content_rows:
        segment, doc_ids = item["text"], item["tags"]
        if not doc_ids:
            # 无出处的断言由 citation_coverage 反映，不进忠实度分母；
            # 但原文要留下来——人工要能逐条判断"是真漏引，还是模型的元说明"。
            metrics.untagged.append(segment[:160])
            continue
        metrics.n_cited += 1
        score = score_claim(segment, doc_ids, contexts, term_threshold)
        if not score.checkable:
            metrics.uncheckable.append(segment[:160])
            continue
        metrics.n_checkable += 1
        term_coverages.append(score.term_coverage)
        numeric_fidelities.append(score.numeric_fidelity)
        if score.supported_lexical:
            metrics.n_supported_lexical += 1
        if score.supported:
            metrics.n_supported += 1
        else:
            metrics.unsupported.append(segment[:160])
            if score.numeric_mismatch:
                metrics.numeric_mismatch.append(
                    f"{segment[:80]} → 数字对不上: {', '.join(score.numeric_mismatch)}"
                )

    metrics.mean_term_coverage = (
        sum(term_coverages) / len(term_coverages) if term_coverages else 0.0
    )
    metrics.mean_numeric_fidelity = (
        sum(numeric_fidelities) / len(numeric_fidelities) if numeric_fidelities else 0.0
    )
    return metrics
