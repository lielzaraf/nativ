"""Street list and request storage. Regular code only, no LLM."""

import csv
import difflib
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path

from nativ.models import Department, IncidentType, StoredRequest, Urgency

STREETS_PATH = Path("data/streets.csv")
REQUESTS_PATH = Path("data/requests.json")
SEED_REQUESTS_PATH = Path("data/requests_seed.json")

# A misspelled street is corrected automatically only when it is this similar.
_AUTO_CORRECT_SIMILARITY = 0.8
_STREET_PREFIX = re.compile(r"^(רחוב|רח'|רח׳|רח)\s+")
_JUNCTION_PREFIX = re.compile(r"^צומת\s+(הרחובות\s+)?")
_HOUSE_NUMBER = re.compile(r"^(.*?)\s*(\d+)\s*[א-ת]?$")


class RequestNotFoundError(Exception):
    """Raised when no open request has the given identifier."""


@dataclass(frozen=True)
class AddressCheck:
    """The result of checking an address against the street list.

    Attributes:
        valid: True when every street in the address exists.
        address: The normalized address when valid, otherwise None.
        unknown_street: The first street that was not found, if any.
        corrected: True when a misspelled street name was corrected.
    """

    valid: bool
    address: str | None
    unknown_street: str | None = None
    corrected: bool = False


def _clean(text: str) -> str:
    """Unify quotes and spaces so that street names compare reliably."""
    text = text.replace("׳", "'").replace("״", '"').replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


@cache
def load_streets(path: Path = STREETS_PATH) -> tuple[str, ...]:
    """Return the municipality's street names."""
    with path.open(encoding="utf-8") as f:
        return tuple(_clean(row["street"]) for row in csv.DictReader(f))


def _split_address(address: str) -> tuple[list[str], str | None]:
    """Split an address into street names and an optional house number."""
    text = _clean(address.split(",")[0])
    is_junction = text.startswith("צומת") or " פינת " in text
    if is_junction:
        text = _JUNCTION_PREFIX.sub("", text)
        parts = re.split(r"\s+פינת\s+|\s+ו(?=\S)", text)
        return [_STREET_PREFIX.sub("", part).strip() for part in parts], None

    text = _STREET_PREFIX.sub("", text)
    match = _HOUSE_NUMBER.match(text)
    if match:
        return [_STREET_PREFIX.sub("", match.group(1)).strip()], match.group(2)
    return [text], None


def _find_street(name: str, streets: tuple[str, ...]) -> tuple[str | None, bool]:
    """Return the matching street name and whether it was corrected."""
    if name in streets:
        return name, False
    close = difflib.get_close_matches(
        name, streets, n=1, cutoff=_AUTO_CORRECT_SIMILARITY
    )
    return (close[0], True) if close else (None, False)


def check_address(address: str, streets: tuple[str, ...] | None = None) -> AddressCheck:
    """Check that every street in an address exists in the street list.

    Args:
        address: An address such as "רחוב הרצל 12" or "צומת הרצל ובן גוריון".
        streets: The street names to check against; defaults to the city list.

    Returns:
        The normalized address, or the first street that was not found.
    """
    streets = load_streets() if streets is None else streets
    names, number = _split_address(address)

    found: list[str] = []
    corrected = False
    for name in names:
        street, was_corrected = _find_street(name, streets)
        if street is None:
            return AddressCheck(valid=False, address=None, unknown_street=name)
        found.append(street)
        corrected = corrected or was_corrected

    if len(found) > 1:
        normalized = " פינת ".join(sorted(found))
    else:
        normalized = f"{found[0]} {number}" if number else found[0]
    return AddressCheck(valid=True, address=normalized, corrected=corrected)


def load_requests(path: Path = REQUESTS_PATH) -> list[StoredRequest]:
    """Return all stored requests, creating the file from the seed if needed."""
    if not path.exists():
        shutil.copyfile(SEED_REQUESTS_PATH, path)
    with path.open(encoding="utf-8") as f:
        return [StoredRequest.model_validate(item) for item in json.load(f)]


def _save_requests(requests: list[StoredRequest], path: Path) -> None:
    data = [request.model_dump() for request in requests]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def find_open_requests(address: str, path: Path = REQUESTS_PATH) -> list[StoredRequest]:
    """Return the open requests at exactly this normalized address."""
    return [
        request
        for request in load_requests(path)
        if request.status == "open" and request.address == address
    ]


def create_request(
    address: str,
    incident_type: IncidentType | None,
    summary: str,
    urgency: Urgency | None,
    department: Department | None = None,
    path: Path = REQUESTS_PATH,
) -> StoredRequest:
    """Open a new request and save it."""
    requests = load_requests(path)
    next_number = max((int(r.request_id.split("-")[1]) for r in requests), default=1000)
    request = StoredRequest(
        request_id=f"N-{next_number + 1}",
        address=address,
        incident_type=incident_type,
        summary=summary,
        urgency=urgency,
        status="open",
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        reports=[summary],
        department=department,
    )
    _save_requests([*requests, request], path)
    return request


def add_report(
    request_id: str, summary: str, path: Path = REQUESTS_PATH
) -> StoredRequest:
    """Link another resident report to an open request.

    Raises:
        RequestNotFoundError: If there is no open request with this identifier.
    """
    requests = load_requests(path)
    for index, request in enumerate(requests):
        if request.request_id == request_id and request.status == "open":
            updated = request.model_copy(
                update={"reports": [*request.reports, summary]}
            )
            requests[index] = updated
            _save_requests(requests, path)
            return updated
    raise RequestNotFoundError(request_id)
