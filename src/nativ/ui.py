"""Gradio chat interface for reporting incidents to the municipality."""

from datetime import datetime

import gradio as gr

from nativ.analysis import AnalysisError
from nativ.conversation import next_turn
from nativ.models import IncidentType, MissingField, RequestAnalysis

_FIELD_LABELS: dict[MissingField, str] = {
    "address": "כתובת",
    "incident_type": "סוג המפגע",
    "details": "פרטים על המפגע",
}
_INCIDENT_TYPE_LABELS: dict[IncidentType, str] = {
    "lighting": "חשמל ותאורה",
    "sanitation": "תברואה וניקיון",
    "roads": "כבישים ומדרכות",
    "water": "מים וביוב",
    "parks": "גינון ועצים",
    "other": "אחר",
}
_URGENCY_LABELS = {"low": "נמוכה", "medium": "בינונית", "high": "גבוהה"}


def format_analysis(analysis: RequestAnalysis) -> str:
    """Format a structured analysis as Hebrew text for the interface.

    Args:
        analysis: The structured result returned by the analysis module.

    Returns:
        A readable Hebrew summary of the request and any missing information.
    """
    address = analysis.address or "לא צוין"
    incident_type = (
        _INCIDENT_TYPE_LABELS[analysis.incident_type]
        if analysis.incident_type
        else "לא צוין"
    )
    summary = analysis.summary or "לא ניתן להפיק תיאור קצר"
    urgency = _URGENCY_LABELS[analysis.urgency] if analysis.urgency else "לא נקבעה"
    urgency_reason = analysis.urgency_reason or "לא נמסר הסבר"

    lines = [
        f"כתובת: {address}",
        f"סוג המפגע: {incident_type}",
        f"סיכום: {summary}",
        f"דחיפות: {urgency}",
        f"הסבר לדחיפות: {urgency_reason}",
    ]
    if analysis.missing_fields:
        missing = ", ".join(_FIELD_LABELS[field] for field in analysis.missing_fields)
        lines.append(f"מידע להשלמה: {missing}")
    else:
        lines.append("מידע להשלמה: אין")

    return "\n".join(lines)


_DONE_PREFIX = "תודה! הפנייה מוכנה לפתיחה."
_INCOMPLETE_PREFIX = "לא הצלחתי להשלים את כל הפרטים. הפנייה תועבר לבדיקה של נציג."
_ERROR_MESSAGE = "ניתוח הפנייה נכשל. נסו שוב מאוחר יותר."


def _message_text(content: object) -> str:
    """Extract plain text from a Gradio chat message content."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return " ".join(_message_text(part) for part in content)
    return ""


def current_request_messages(history: list[dict], message: str) -> list[str]:
    """Return the resident's messages that belong to the request in progress.

    A request ends when the assistant sends a final summary; messages after it
    start a new request.

    Args:
        history: The Gradio chat history, as a list of role/content messages.
        message: The resident's new message.

    Returns:
        The resident's messages for the current request, oldest first.
    """
    resident_messages: list[str] = []
    for item in history:
        text = _message_text(item.get("content"))
        if item.get("role") == "user":
            resident_messages.append(text)
        elif text.startswith((_DONE_PREFIX, _INCOMPLETE_PREFIX)):
            resident_messages = []
    return [*resident_messages, message]


def respond(message: str, history: list[dict]) -> str:
    """Reply to the resident: a follow-up question or the final summary.

    Args:
        message: The resident's new message.
        history: The Gradio chat history so far.

    Returns:
        The assistant's reply in Hebrew.
    """
    resident_messages = current_request_messages(history, message)
    try:
        turn = next_turn(resident_messages, received_at=datetime.now().astimezone())
    except AnalysisError:
        return _ERROR_MESSAGE

    if turn.question is not None:
        return turn.question
    prefix = _DONE_PREFIX if turn.complete else _INCOMPLETE_PREFIX
    return f"{prefix}\n\n{format_analysis(turn.analysis)}"


demo = gr.ChatInterface(
    fn=respond,
    chatbot=gr.Chatbot(label="נתיב", rtl=True, height=450),
    textbox=gr.Textbox(placeholder="תארו את המפגע", rtl=True),
    title="דיווח על מפגע",
    flagging_mode="never",
)


def main() -> None:
    """Launch the Gradio interface in a local browser."""
    demo.launch()


if __name__ == "__main__":
    main()
