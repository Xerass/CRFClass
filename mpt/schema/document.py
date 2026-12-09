"""Canonical Document / Block records. The only input format downstream modules accept."""
from typing import Literal

from pydantic import BaseModel, model_validator


class Block(BaseModel):
    block_id: int
    page: int
    text: str
    bbox: tuple[float, float, float, float]
    page_width: float
    page_height: float
    font_height: float          # native: span size; OCR: line height
    line_spacing_above: float
    is_ocr: bool
    n_tokens: int               # whitespace tokens


class Labels(BaseModel):
    agendas: list[str]
    sub_agendas: dict[str, list[str]] = {}      # keyed by parent agenda
    category: Literal["Research", "Development"]

    @model_validator(mode="after")
    def _check(self):
        if not self.agendas:
            raise ValueError("at least one agenda required")
        if not set(self.sub_agendas) <= set(self.agendas):
            raise ValueError("sub_agendas keyed by an agenda not in agendas")
        return self


class LabelMeta(BaseModel):
    origin: Literal["staff_assigned", "researcher_assigned_expert_validated",
                    "researcher_assigned_external"]
    assigned_at: str | None = None
    changed_by_validator: bool | None = None


class Document(BaseModel):
    doc_id: str
    pdf_path: str | None = None
    source: Literal["institutional", "external"]
    manuscript_type: Literal["terminal_report", "thesis", "external_paper"]
    submission_year: int | None = None
    department: str | None = None   # stratification/inventory only, never a model feature
    title: str | None = None
    page_count: int | None = None
    ocr_pages: list[int] = []       # pages routed to OCR
    blocks: list[Block] = []
    section_annotation: list[str] | None = None   # one BI tag per block
    labels: Labels | None = None
    label_meta: LabelMeta | None = None

    @model_validator(mode="after")
    def _check(self):
        if (self.source == "external") != (self.manuscript_type == "external_paper"):
            raise ValueError(f"{self.doc_id}: source and manuscript_type disagree")
        if [b.block_id for b in self.blocks] != list(range(len(self.blocks))):
            raise ValueError(f"{self.doc_id}: block_ids must be 0..n-1")
        if self.section_annotation is not None and len(self.section_annotation) != len(self.blocks):
            raise ValueError(f"{self.doc_id}: one annotation tag per block required")
        if self.labels is not None and self.label_meta is None:
            raise ValueError(f"{self.doc_id}: labels need label_meta")
        return self

    @property
    def ocr_page_fraction(self) -> float | None:
        if not self.page_count:
            return None
        return len(set(self.ocr_pages)) / self.page_count
