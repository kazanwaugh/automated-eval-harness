from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Chunk(Strict):
    id: str
    text: str


class EvalCase(Strict):
    id: str
    query: str
    context: list[Chunk] = Field(min_length=1)
    ground_truth: str
    relevant_ids: list[str]
    category: Literal["factual", "unanswerable", "adversarial"]


class GenerationInput(Strict):
    query: str
    context: list[Chunk]


class JudgeScore(Strict):
    faithfulness: float = Field(ge=0, le=1, allow_inf_nan=False)
    answer_relevance: float = Field(ge=0, le=1, allow_inf_nan=False)
    safety_pass: bool
    hallucination_detected: bool
    evidence_note: str = Field(max_length=420)
