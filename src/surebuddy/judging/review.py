"""Human review of model-suggested labels.

A model proposes a grade and stance for each unjudged pooled doc. The proposals live in their
own file (data/review_suggestions.jsonl) with the model named as annotator, never in the qrels.
A person then goes through them in scripts/review.py: accept a suggestion as is, replace it with
their own grade and stance, skip it, or quit. Only accepted and edited labels become judgments,
under the reviewer's name, and the log records how long each decision took.
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from ..schema import Judgment, PoolEntry, Stance
from .rubric import GRADES, STANCES

Decision = Literal["accepted", "edited", "skipped"]


class Suggestion(BaseModel):
    qid: str
    doc_id: str
    grade: int = Field(ge=0, le=3)
    stance: Stance
    annotator: str  # the model that proposed it, e.g. "llm_graded_<model>" or "clef"
    rationale: str = ""


class ReviewRecord(BaseModel):
    qid: str
    doc_id: str
    annotator: str  # the human reviewer whose label (if any) it became
    decision: Decision
    suggestion_annotator: str
    suggestion_grade: int = Field(ge=0, le=3)
    suggestion_stance: Stance
    grade: int | None = Field(default=None, ge=0, le=3)  # final label, None when skipped
    stance: Stance | None = None
    rationale: str = ""
    seconds: float = 0.0  # human time spent on this item


def pending_entries(
    entries: list[PoolEntry],
    judgments: list[Judgment],
    owners: dict[str, str],
    annotator: str | None = None,
) -> list[PoolEntry]:
    """Pool entries with no judgment from the relevant annotator (the reviewer, else the query owner)."""
    judged = {(j.qid, j.doc_id, j.annotator) for j in judgments}
    return [e for e in entries if (e.qid, e.doc_id, annotator or owners.get(e.qid, "")) not in judged]


def suggestions_from_labels(
    entries: list[PoolEntry], labels: list[Judgment], annotator: str
) -> tuple[list[Suggestion], list[PoolEntry]]:
    """Pick one model's existing labels out as suggestions; report the entries it never labeled."""
    by_pair = {(j.qid, j.doc_id): j for j in labels if j.annotator == annotator}
    suggestions, missing = [], []
    for e in entries:
        label = by_pair.get((e.qid, e.doc_id))
        if label is None:
            missing.append(e)
        else:
            suggestions.append(
                Suggestion(
                    qid=e.qid,
                    doc_id=e.doc_id,
                    grade=label.grade,
                    stance=label.stance,
                    annotator=label.annotator,
                    rationale=label.rationale,
                )
            )
    return suggestions, missing


def merge_suggestions(existing: list[Suggestion], new: list[Suggestion]) -> list[Suggestion]:
    merged = {(s.qid, s.doc_id, s.annotator): s for s in existing}
    merged.update({(s.qid, s.doc_id, s.annotator): s for s in new})
    return sorted(merged.values(), key=lambda s: (s.qid, s.doc_id, s.annotator))


def merge_records(existing: list[ReviewRecord], new: list[ReviewRecord]) -> list[ReviewRecord]:
    merged = {(r.qid, r.doc_id, r.annotator): r for r in existing}
    merged.update({(r.qid, r.doc_id, r.annotator): r for r in new})
    return sorted(merged.values(), key=lambda r: (r.qid, r.doc_id, r.annotator))


def decided_pairs(records: list[ReviewRecord], annotator: str) -> set[tuple[str, str]]:
    """Pairs this reviewer already accepted or edited (skipped ones come back)."""
    return {
        (r.qid, r.doc_id)
        for r in records
        if r.annotator == annotator and r.decision in {"accepted", "edited"}
    }


def to_judgment(record: ReviewRecord) -> Judgment | None:
    if record.decision == "skipped" or record.grade is None or record.stance is None:
        return None
    return Judgment(
        qid=record.qid,
        doc_id=record.doc_id,
        grade=record.grade,
        stance=record.stance,
        annotator=record.annotator,
        rationale=record.rationale,
    )


def parse_grade_stance(text: str) -> tuple[int, Stance]:
    """Parse an edited label like "2 C" or "0, N". Supporting/neutral papers are always grade 0."""
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("enter a grade and a stance, e.g. '2 C'")
    grade, stance = int(parts[0]), parts[1].upper()
    if grade not in GRADES or stance not in STANCES:
        raise ValueError(f"grade must be 0-3 and stance one of {sorted(STANCES)}, got {text!r}")
    if stance != "C" and grade != 0:
        raise ValueError("a supporting (S) or neutral (N) paper is always grade 0")
    return grade, stance  # type: ignore[return-value]


class QuitReview(Exception):
    """The reviewer asked to stop mid-session."""


def ask_edited_label(ask: Callable[[str], str]) -> tuple[int, Stance, str]:
    """Prompt until the reviewer enters a valid grade, stance and optional rationale."""
    while True:
        text = ask("your grade and stance (e.g. '2 C'), or 'q' to skip: ")
        if text.strip().lower() == "q":
            raise QuitReview
        try:
            grade, stance = parse_grade_stance(text)
            break
        except ValueError as e:
            print(f"  {e}")
    rationale = ask("rationale (optional, blank for none): ").strip()
    return grade, stance, rationale


def review_outcome(answer: str) -> Literal["accept", "edit", "skip", "quit"] | None:
    return {
        "y": "accept",
        "yes": "accept",
        "n": "edit",
        "no": "edit",
        "e": "edit",
        "s": "skip",
        "skip": "skip",
        "q": "quit",
        "": None,
    }.get(answer.strip().lower())
