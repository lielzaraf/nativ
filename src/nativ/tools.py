"""Open a new request or link the report to an existing one, using tool calling.

Regular code finds the open requests at the same address. Only when there are
some does the LLM decide, by choosing a tool, whether the report describes the
same incident as one of them. The application then runs the chosen tool.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from nativ import storage
from nativ.llm import MODEL, get_client
from nativ.models import Department, RequestAnalysis, StoredRequest

_INSTRUCTIONS = """קיבלת דיווח חדש של תושב ורשימה של פניות פתוחות באותה כתובת.
קרא לכלי המתאים: אם הדיווח מתאר את אותו מפגע כמו אחת הפניות הפתוחות, גם אם
במילים אחרות, צרף אותו לפנייה הזו. אחרת, פתח פנייה חדשה."""


@dataclass(frozen=True)
class Submission:
    """What happened to a completed report.

    Attributes:
        action: "opened" for a new request, "linked" for an existing one.
        request: The request that was opened or that the report was linked to.
    """

    action: Literal["opened", "linked"]
    request: StoredRequest


def _tool_definitions(candidate_ids: list[str]) -> list[ChatCompletionToolParam]:
    """Describe the two tools; request_id may only be one of the candidates."""
    return [
        {
            "type": "function",
            "function": {
                "name": "open_request",
                "description": (
                    "פתיחת פנייה חדשה, כשהדיווח מתאר מפגע שאין עליו פנייה "
                    "פתוחה באותה כתובת."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "הסבר קצר למה זה מפגע חדש.",
                        }
                    },
                    "required": ["reason"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "link_to_request",
                "description": ("צירוף הדיווח לפנייה פתוחה קיימת שמתארת את אותו מפגע."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "request_id": {
                            "type": "string",
                            "enum": candidate_ids,
                            "description": "מזהה הפנייה הפתוחה שמתארת את אותו מפגע.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "הסבר קצר למה זה אותו מפגע.",
                        },
                    },
                    "required": ["request_id", "reason"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        },
    ]


def _describe(analysis: RequestAnalysis, candidates: list[StoredRequest]) -> str:
    """Serialize the new report and the candidates as JSON for the LLM."""
    data = {
        "new_report": {
            "incident_type": analysis.incident_type,
            "summary": analysis.summary,
        },
        "open_requests": [
            {
                "request_id": c.request_id,
                "incident_type": c.incident_type,
                "summary": c.summary,
            }
            for c in candidates
        ],
    }
    return json.dumps(data, ensure_ascii=False)


def _choose_tool(
    analysis: RequestAnalysis, candidates: list[StoredRequest]
) -> tuple[str, dict]:
    """Ask the LLM to pick exactly one tool, and return its name and arguments."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "developer", "content": _INSTRUCTIONS},
        {"role": "user", "content": _describe(analysis, candidates)},
    ]
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=_tool_definitions([c.request_id for c in candidates]),
        tool_choice="required",
        temperature=0,
    )
    # Gemini's OpenAI-compatible API may return several calls; we act on the first.
    tool_call = response.choices[0].message.tool_calls[0]
    return tool_call.function.name, json.loads(tool_call.function.arguments)


def submit(
    analysis: RequestAnalysis, address: str, department: Department | None = None
) -> Submission:
    """Open a new request or link the report to an open one at the same address.

    Args:
        analysis: A complete analysis of the resident's report.
        address: The address after it was checked against the street list.
        department: The responsible department, saved with a new request.

    Returns:
        Whether a request was opened or linked, and which one.
    """
    summary = analysis.summary or ""

    def open_request(reason: str) -> Submission:
        request = storage.create_request(
            address, analysis.incident_type, summary, analysis.urgency, department
        )
        return Submission(action="opened", request=request)

    def link_to_request(request_id: str, reason: str) -> Submission:
        request = storage.add_report(request_id, summary)
        return Submission(action="linked", request=request)

    candidates = storage.find_open_requests(address)
    if not candidates:
        return open_request(reason="אין פניות פתוחות בכתובת הזו")

    name2func: dict[str, Callable[..., Submission]] = {
        "open_request": open_request,
        "link_to_request": link_to_request,
    }
    try:
        name, arguments = _choose_tool(analysis, candidates)
        return name2func[name](**arguments)
    except (
        OpenAIError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        storage.RequestNotFoundError,
    ):
        # Never lose a report: if the decision fails, open a new request.
        return open_request(reason="לא ניתן היה לבדוק כפילות")
