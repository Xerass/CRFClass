"""Inference output record. Fixed structure regardless of model."""
from typing import Literal

from pydantic import BaseModel, model_validator

SCHEMA_VERSION = "1.0.0"


class AgendaPrediction(BaseModel):
    labels: list[str]
    confidences: dict[str, float]           # calibrated, all agendas
    runner_up: dict | None = None           # {"label": str, "score": float}


class SubAgendaPrediction(BaseModel):
    agenda: str
    sub_agenda: str
    score: float
    decision: bool


class CategoryPrediction(BaseModel):
    label: Literal["Research", "Development"]
    confidence: float


class SectionSpan(BaseModel):
    role: str
    page_start: int
    page_end: int
    block_start: int
    block_end: int


class Evidence(BaseModel):
    head: Literal["agenda", "sub_agenda", "category"]
    section: str
    attention_weight: float


class SimilarDocument(BaseModel):
    doc_id: str
    score: float


class OutputRecord(BaseModel):
    schema_version: str = SCHEMA_VERSION
    doc_id: str
    bundle_version: str
    status: Literal["classified", "classified_with_flags", "failed"]
    failed_stage: Literal["parsing"] | None = None
    research_agenda: AgendaPrediction | None = None
    sub_agendas: list[SubAgendaPrediction] = []
    research_category: CategoryPrediction | None = None
    sections: list[SectionSpan] = []
    evidence: list[Evidence] = []
    segmentation_confidence: float | None = None
    flags: list[str] = []
    ocr_page_fraction: float | None = None
    similar_documents: list[SimilarDocument] = []
    timings_ms: dict[str, float] = {}

    @model_validator(mode="after")
    def _check(self):
        if self.status == "failed":
            if self.failed_stage is None or self.research_agenda is not None:
                raise ValueError("failed record needs failed_stage and no classification")
            return self
        if self.research_agenda is None or self.research_category is None:
            raise ValueError("classified record needs agenda and category")
        if (self.status == "classified_with_flags") != bool(self.flags):
            raise ValueError("status must be classified_with_flags iff flags are raised")
        parents = set(self.research_agenda.labels)
        if any(s.decision and s.agenda not in parents for s in self.sub_agendas):
            raise ValueError("sub-agenda assigned outside predicted agendas")
        if any(s.doc_id == self.doc_id for s in self.similar_documents):
            raise ValueError("document appears in its own similar list")
        return self

    def comparable(self) -> dict:
        """Record without timings, for same-input-same-output checks."""
        return self.model_dump(exclude={"timings_ms"})
