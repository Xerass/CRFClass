"""Bridge from Stage 1 to Stage 2: CRF tags -> sections -> classifier inputs."""
from mpt.evaluation.metrics import tags_to_spans
from mpt.schema import Document
from mpt.schema.output import SectionSpan


def extract_sections(doc: Document, tags: list[str]) -> list[SectionSpan]:
    """One tag per block -> sections in document order, with block and page ranges."""
    return [SectionSpan(role=role, block_start=start, block_end=end,
                        page_start=doc.blocks[start].page, page_end=doc.blocks[end].page)
            for role, start, end in sorted(tags_to_spans(tags), key=lambda s: s[1])]


def classifier_inputs(doc: Document, sections: list[SectionSpan],
                      results_blocks: int = 3) -> tuple[list[str | None], list[int]]:
    """-> ([title, abstract, objectives, results opening], block ids used).
    Missing sections are None."""
    ids = {"Abstract": [], "Objectives": [], "Results": []}
    for s in sections:
        if s.role in ids:
            ids[s.role] += range(s.block_start, s.block_end + 1)
    ids["Results"] = ids["Results"][:results_blocks]

    texts = [" ".join(doc.blocks[i].text for i in v).strip() or None for v in ids.values()]
    return [doc.title or None, *texts], sorted(i for v in ids.values() for i in v)
