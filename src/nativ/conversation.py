"""Multi-turn intake: ask follow-up questions until a request is complete."""

from dataclasses import dataclass
from datetime import datetime

from nativ.analysis import analyze_request
from nativ.models import MissingField, Request, RequestAnalysis

MAX_FOLLOW_UPS = 3

# Asked in this order; details first, because it often reveals the incident type too.
_FOLLOW_UP_QUESTIONS: dict[MissingField, str] = {
    "details": "אפשר לפרט מה בדיוק הבעיה? למשל מה נשבר או מה רואים במקום.",
    "incident_type": "באיזה סוג מפגע מדובר? למשל תאורה, אשפה, כביש, מים או עצים.",
    "address": "איפה בדיוק נמצא המפגע? נא לציין רחוב ומספר בית, או צומת.",
}


@dataclass(frozen=True)
class TurnResult:
    """The outcome of one resident turn.

    Attributes:
        analysis: The analysis of everything the resident has written so far.
        question: The follow-up question to ask, or None when the intake is over.
        complete: True when no information is missing.
    """

    analysis: RequestAnalysis
    question: str | None
    complete: bool


def combine_messages(resident_messages: list[str]) -> str:
    """Join the resident's messages into one request text, oldest first."""
    return "\n".join(text.strip() for text in resident_messages if text.strip())


def next_turn(resident_messages: list[str], received_at: datetime) -> TurnResult:
    """Analyze the conversation so far and decide whether to ask a follow-up.

    Args:
        resident_messages: Everything the resident wrote in this request, oldest first.
        received_at: When the request was first received.

    Returns:
        The analysis, and either the next follow-up question or None when done.

    Raises:
        AnalysisError: If the analysis fails.
    """
    request = Request(text=combine_messages(resident_messages), received_at=received_at)
    analysis = analyze_request(request)
    complete = not analysis.missing_fields

    follow_ups_asked = len(resident_messages) - 1
    if complete or follow_ups_asked >= MAX_FOLLOW_UPS:
        return TurnResult(analysis=analysis, question=None, complete=complete)

    for field, question in _FOLLOW_UP_QUESTIONS.items():
        if field in analysis.missing_fields:
            return TurnResult(analysis=analysis, question=question, complete=False)
    return TurnResult(analysis=analysis, question=None, complete=complete)
