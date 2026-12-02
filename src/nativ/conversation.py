"""Multi-turn intake: ask follow-up questions, check the address, route, then submit."""

from dataclasses import dataclass
from datetime import datetime

from nativ.analysis import analyze_request
from nativ.models import MissingField, Request, RequestAnalysis
from nativ.routing import RoutingResult, route
from nativ.storage import check_address
from nativ.tools import Submission, submit

MAX_FOLLOW_UPS = 3

# Asked in this order; details first, because it often reveals the incident type too.
_FOLLOW_UP_QUESTIONS: dict[MissingField, str] = {
    "details": "אפשר לפרט מה בדיוק הבעיה? למשל מה נשבר או מה רואים במקום.",
    "incident_type": "באיזה סוג מפגע מדובר? למשל תאורה, אשפה, כביש, מים או עצים.",
    "address": "איפה בדיוק נמצא המפגע? נא לציין רחוב ומספר בית, או צומת.",
}
_UNKNOWN_STREET_QUESTION = (
    'לא מצאתי את הרחוב "{street}" ברשימת הרחובות של העירייה. '
    "אפשר לבדוק את שם הרחוב ולכתוב שוב את הכתובת?"
)


@dataclass(frozen=True)
class TurnResult:
    """The outcome of one resident turn.

    Attributes:
        analysis: The analysis of everything the resident has written so far.
        question: The follow-up question to ask, or None when the intake is over.
        complete: True when no information is missing and the address exists.
        submission: The opened or linked request, when the intake is complete.
        routing: The responsible department, when the intake is complete.
    """

    analysis: RequestAnalysis
    question: str | None
    complete: bool
    submission: Submission | None = None
    routing: RoutingResult | None = None


def combine_messages(resident_messages: list[str]) -> str:
    """Join the resident's messages into one request text, oldest first."""
    return "\n".join(text.strip() for text in resident_messages if text.strip())


def _next_question(analysis: RequestAnalysis) -> str | None:
    """Return the question for the first missing field, if any."""
    for field, question in _FOLLOW_UP_QUESTIONS.items():
        if field in analysis.missing_fields:
            return question
    return None


def next_turn(resident_messages: list[str], received_at: datetime) -> TurnResult:
    """Analyze the conversation so far and decide what to do next.

    Args:
        resident_messages: Everything the resident wrote in this request, oldest first.
        received_at: When the request was first received.

    Returns:
        A follow-up question, or the final analysis with the submitted request.

    Raises:
        AnalysisError: If the analysis fails.
    """
    request = Request(text=combine_messages(resident_messages), received_at=received_at)
    analysis = analyze_request(request)
    can_ask = len(resident_messages) - 1 < MAX_FOLLOW_UPS

    question = _next_question(analysis)
    if question is None and analysis.address is not None:
        check = check_address(analysis.address)
        if check.valid:
            analysis = analysis.model_copy(update={"address": check.address})
            routing = route(analysis)
            department = routing.department if routing else None
            submission = submit(analysis, check.address, department)
            return TurnResult(
                analysis, None, complete=True, submission=submission, routing=routing
            )
        question = _UNKNOWN_STREET_QUESTION.format(street=check.unknown_street)

    return TurnResult(analysis, question if can_ask else None, complete=False)
