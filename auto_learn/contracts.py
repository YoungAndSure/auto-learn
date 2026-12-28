from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CoreState(TypedDict, total=False):
    seq: int
    version: int
    source: int
    origin: str
    previous_source: int
    limited: bool
    goal: str
    queries: list[str]
    extra: list
    deck: dict
    archive: dict
    current: str
    phase: str
    message: str
    prompt: str
    ticket: str
    action: str
    argument: str
    submission: str
    folder: str
    original: str
    result: str
    seed_used: bool
    restore: bool
    dispute: str
    lesson_path: str
    discussion: str
    last_sync: str
    logged_through: dict[str, int]
    unit_base: str
    unit_input: dict
    auto_start: bool


class State(CoreState, total=False):
    curriculum: dict
    progress: dict
    cursor: dict
    dispatch: str


class Note(BaseModel):
    summary: Text
    questions: list[Text]
    anchors: list[Text]


class MainLine(BaseModel):
    topic: Text
    sources: list[Text] = Field(min_length=1)


class Map(BaseModel):
    overview: Text
    lines: list[MainLine] = Field(min_length=1, max_length=12)


class Candidate(BaseModel):
    prompt: Text
    reason: Text
    sources: list[Text]
    explicit: bool = False
    excerpt: str = ""


class Ideas(BaseModel):
    items: list[Candidate] = Field(max_length=12)


class Question(BaseModel):
    prompt: Text
    why: Text
    origins: list[Text] = Field(min_length=1)
    criteria: list[Text] = Field(min_length=1, max_length=4)
    requires: list[int] = Field(default_factory=list)
    boundary: str = ""
    optional: bool = False


class Plan(BaseModel):
    goal: Text
    questions: list[Question] = Field(min_length=1)
    seed_question: int = 0


class Help(BaseModel):
    text: Text


class Claim(BaseModel):
    kind: Literal["material", "inference", "example", "transfer", "external"] = "material"
    quote: Text
    meaning: Text
    change: Text
    check: Text
    key: bool
    external: bool = False


class Analysis(BaseModel):
    request: Literal["none", "hint", "explain"] = "none"
    claims: list[Claim]
    terms: list[Text]
    searches: list[Text] = Field(default_factory=list, max_length=2)


class Citation(BaseModel):
    source: Text
    excerpt: Text


class EvidenceCitation(Citation):
    visual: bool = False


class Teaching(BaseModel):
    objection: str = ""
    connection: str = ""
    explanation: Text
    citation: EvidenceCitation
    followup: str = ""


class Finding(BaseModel):
    basis: Literal["evidence", "reasoning"] = "evidence"
    index: int
    quote: Text
    verdict: Literal["supported", "contradicted", "partial", "unresolved", "non_factual"]
    reason: Text
    citations: list[EvidenceCitation]


class Checks(BaseModel):
    findings: list[Finding]


class Mark(BaseModel):
    question: Text
    criterion: int
    status: Literal["met", "missing", "partial", "disputed"]
    quote: str = ""
    finding: int = 0


class Assessment(BaseModel):
    marks: list[Mark]
    feedback: Text
    followup: str = ""
    prerequisite: str = ""
    extension: str = ""
    remaining: dict[str, str] = Field(default_factory=dict)
    blocked_by_evidence: bool = False
