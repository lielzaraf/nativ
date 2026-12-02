"""Shared data types for resident requests and their analysis."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

IncidentType = Literal["lighting", "sanitation", "roads", "water", "parks", "other"]
Urgency = Literal["low", "medium", "high"]
MissingField = Literal["address", "incident_type", "details"]
RequestStatus = Literal["open", "closed"]
Department = Literal[
    "מחלקת חשמל ותאורה",
    "מחלקת תברואה",
    "מחלקת דרכים ותנועה",
    "תאגיד המים והביוב",
    "מחלקת גינון ונוף",
    "השירות הווטרינרי",
    "מוקד הפיקוח העירוני",
]


@dataclass(frozen=True)
class Request:
    """A resident's submitted report.

    Attributes:
        text: The free-form text submitted by the resident.
        received_at: The time the request was received, preferably timezone-aware.
    """

    text: str
    received_at: datetime


class RequestAnalysis(BaseModel):
    """Structured summary produced from a resident request."""

    address: str | None
    incident_type: IncidentType | None
    summary: str | None
    urgency: Urgency | None
    urgency_reason: str | None
    missing_fields: list[MissingField]


class StoredRequest(BaseModel):
    """A municipal service request kept in storage.

    Attributes:
        request_id: A unique identifier, such as "N-1001".
        address: The normalized address, such as "הרצל 12".
        incident_type: The incident category, if known.
        summary: A short description of the incident.
        urgency: The urgency level, if known.
        status: Whether the request is still open.
        created_at: When the request was opened, in ISO 8601 format.
        reports: The summaries of all resident reports linked to this request.
        department: The department responsible for the request, if known.
    """

    request_id: str
    address: str
    incident_type: IncidentType | None
    summary: str
    urgency: Urgency | None
    status: RequestStatus
    created_at: str
    reports: list[str]
    department: Department | None = None
