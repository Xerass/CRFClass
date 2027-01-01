"""Removes text that could leak the label."""
import re
from collections import defaultdict

from mpt.schema import Block, Document
from mpt.training.segmentation.baselines import normalize_heading

TOC_LINE = re.compile(r"(\.\s?){5,}\s*[\divxlc]+\b", re.IGNORECASE)
BACK_MATTER = re.compile(r"(references|bibliography|literature cited|appendix( \w+)?|appendices)")


def repeated_margins(blocks: list[Block], margin: float, min_share: float) -> set[int]:
    """Ids of headers, footers and page numbers."""
    pages, ids = defaultdict(set), defaultdict(list)
    for b in blocks:
        top, bottom = b.bbox[3] < margin * b.page_height, b.bbox[1] > (1 - margin) * b.page_height
        if top or bottom:
            key = (top, re.sub(r"[\d\s]+", "", b.text.lower()))
            pages[key].add(b.page)
            ids[key].append(b.block_id)
    needed = max(3, min_share * len({b.page for b in blocks}))
    return {i for key, p in pages.items() if len(p) >= needed for i in ids[key]}


def trim_ends(blocks: list[Block]) -> list[Block]:
    """Keep from the abstract up to the references."""
    names, half = [normalize_heading(b.text) for b in blocks], len(blocks) // 2
    start = next((i for i in range(half) if names[i] == "abstract"), 0)
    end = next((i for i in range(half, len(blocks)) if BACK_MATTER.fullmatch(names[i])), len(blocks))
    return blocks[start:end]


def remove_names(text: str, names: list[str]) -> str:
    """Delete names; short ones must match case."""
    for n in names:
        flags = re.IGNORECASE if len(n) > 4 else 0
        text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", " ", text, flags=flags)
    return " ".join(text.split())


def clean_document(doc: Document, cfg: dict, names: list[str] = ()) -> Document:
    """Cleaned copy with renumbered blocks."""
    if doc.section_annotation is not None:
        raise ValueError(f"{doc.doc_id}: clean before annotating")
    drop = repeated_margins(doc.blocks, cfg["margin"], cfg["min_page_share"])
    kept = [b for b in doc.blocks if b.block_id not in drop and not TOC_LINE.search(b.text)]

    names = sorted({*names, *([doc.department] if doc.department else [])}, key=len, reverse=True)
    blocks = []
    for b in trim_ends(kept):
        text = remove_names(b.text, names)
        if text:
            blocks.append(b.model_copy(update={"block_id": len(blocks), "text": text,
                                               "n_tokens": len(text.split())}))
    return Document(**{**doc.model_dump(), "blocks": [b.model_dump() for b in blocks]})
