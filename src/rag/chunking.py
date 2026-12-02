"""文档切分与父子检索（parent-child retrieval）。

为什么必须切分：
整篇文档当一个检索单元时，向量是"全文主题的平均"。一篇 2000 字的论文里，
真正回答问题的那两句话只占 10%，它们的信号被稀释掉，短查询与整篇文档的
相似度天然偏低 —— 检索排序会失真。切小之后，每个单元语义更集中。

为什么切完还要回父文档：
只把 300 字的小块交给生成，会丢掉上下文（"该剂量""上述试验"指代不明）。
所以切成小块**检索**（提高精度），命中后回填**父文档**（保住上下文）。

为什么按句界切而不是按固定字符窗口：
按字符硬切会把 "non-small-cell lung cancer" 切成 "non-small-ce" + "ll lung cancer"，
两边都变成噪声。先在句界切开，再在句子粒度上装箱，是零依赖条件下最稳的做法；
真上生产可以换成基于 tokenizer 的切分或语义切分，接口不变。

设计约束：
- 短文档（<= chunk_size）不切，parent_id 留空 —— 保持"整篇即检索单元"的旧行为，
  避免为几条 KG 三元组也造一层父子关系。
- 切分必须是确定性的：同一文档、同一参数，永远得到同样的 chunk 序列。
  否则索引重建后 doc_id 漂移，缓存键与评测口径全乱。
"""
from __future__ import annotations

import re

from ..data.corpus import Document

# 句界：中英文句号/问号/叹号/分号后跟空白。分号也算，因为医学摘要里
# "Primary outcome: X; Secondary: Y" 这种并列结构按分号切更贴语义。
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？;])\s+")


def split_sentences(text: str) -> list[str]:
    """按句界切分，保留句子原文（不做任何改写，保证 quote 校验能对上）。"""
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _hard_split(sentence: str, size: int) -> list[str]:
    """单句超长（无句界的表格/三元组串）时按字符兜底切，避免单块无限大。"""
    if len(sentence) <= size:
        return [sentence]
    return [sentence[i : i + size] for i in range(0, len(sentence), size)]


def chunk_text(text: str, size: int, overlap: int, min_size: int = 80) -> list[str]:
    """把长文本装箱成若干块，相邻块之间保留 overlap 字符的尾部句子重叠。

    overlap 的作用是防止答案正好落在切缝上：一句话被切成两半时，两边的
    向量都不完整，谁都召不回来。重叠一句到两句是最便宜的对冲。
    """
    text = text.strip()
    if size <= 0 or len(text) <= size:
        return [text] if text else []

    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_hard_split(s, size))

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sentence in sentences:
        if buf and buf_len + len(sentence) + 1 > size:
            chunks.append(" ".join(buf))
            # 从尾部倒着取句子，凑够 overlap 就停（取整句，不切半句）。
            # 至少保留一句：最后一句若比 overlap 还长，按"凑够就停"会一个都不留，
            # 等于没有重叠——那正是切缝丢答案的场景。宁可让块略超尺寸，也要保住重叠。
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(buf):
                if tail and tail_len + len(prev) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
                if tail_len >= overlap:
                    break
            buf, buf_len = tail, tail_len
        buf.append(sentence)
        buf_len += len(sentence) + 1
    if buf:
        chunks.append(" ".join(buf))

    # 尾块过短通常是最后一句话，单独成块只会多一个低信息量单元，并回上一块
    if len(chunks) > 1 and len(chunks[-1]) < min_size:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()
    return chunks


def chunk_document(doc: Document, size: int, overlap: int, min_size: int = 80) -> list[Document]:
    """把一个 Document 切成若干检索单元；短文档原样返回（parent_id 为空）。"""
    pieces = chunk_text(doc.text, size, overlap, min_size)
    if len(pieces) <= 1:
        return [doc]
    return [
        Document(
            doc_id=f"{doc.doc_id}#c{i}",
            source=doc.source,
            title=doc.title,
            text=piece,
            url=doc.url,
            study_type=doc.study_type,
            evidence_level=doc.evidence_level,
            year=doc.year,
            parent_id=doc.doc_id,
            chunk_index=i,
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_documents(
    docs: list[Document], size: int, overlap: int, min_size: int = 80
) -> list[Document]:
    """批量切分，保持原文档顺序（确定性：影响 BM25 下标与并列时的排序）。"""
    out: list[Document] = []
    for doc in docs:
        out.extend(chunk_document(doc, size, overlap, min_size))
    return out


def parent_of(doc_id: str) -> str:
    """从 chunk id 反查父文档 id。评测与引用归一时要用。"""
    return doc_id.split("#", 1)[0] if "#" in doc_id else doc_id
