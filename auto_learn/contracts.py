from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class State(TypedDict, total=False):
    seq: int
    version: int
    source: int
    goal: str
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
    quote: Text
    meaning: Text
    change: Text
    check: Text
    key: bool
    external: bool = False


class Analysis(BaseModel):
    claims: list[Claim]
    terms: list[Text]
    searches: list[Text] = Field(default_factory=list, max_length=2)


class Citation(BaseModel):
    source: Text
    excerpt: Text


class Finding(BaseModel):
    index: int
    verdict: Literal["supported", "contradicted", "partial", "unresolved", "non_factual"]
    reason: Text
    citations: list[Citation]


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
