import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import OpenAIError

from nativ import tools
from nativ.models import RequestAnalysis, StoredRequest

ANALYSIS = RequestAnalysis(
    address="הרצל 12",
    incident_type="roads",
    summary="בור ענק בכביש",
    urgency="high",
    urgency_reason="סכנה",
    missing_fields=[],
)
OPEN_REQUEST = StoredRequest(
    request_id="N-1001",
    address="הרצל 12",
    incident_type="roads",
    summary="בור בכביש",
    urgency="high",
    status="open",
    created_at="2026-11-30T08:15:00+02:00",
    reports=["בור בכביש"],
)


def _client_choosing(name: str, arguments: dict) -> SimpleNamespace:
    tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    create = Mock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[tool_call]))]
        )
    )
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


class SubmitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = patch.object(tools, "storage").start()
        self.addCleanup(patch.stopall)
        self.storage.RequestNotFoundError = type(
            "RequestNotFoundError", (Exception,), {}
        )
        self.storage.create_request.return_value = OPEN_REQUEST.model_copy(
            update={"request_id": "N-1005"}
        )
        self.storage.add_report.return_value = OPEN_REQUEST

    def test_opens_without_calling_the_llm_when_nothing_is_open(self) -> None:
        self.storage.find_open_requests.return_value = []
        with patch.object(tools, "get_client") as get_client:
            result = tools.submit(ANALYSIS, "הרצל 12")

        get_client.assert_not_called()
        self.assertEqual(result.action, "opened")

    def test_links_when_the_llm_chooses_an_open_request(self) -> None:
        self.storage.find_open_requests.return_value = [OPEN_REQUEST]
        client = _client_choosing(
            "link_to_request", {"request_id": "N-1001", "reason": "אותו בור"}
        )
        with patch.object(tools, "get_client", return_value=client):
            result = tools.submit(ANALYSIS, "הרצל 12")

        self.assertEqual(result.action, "linked")
        self.storage.add_report.assert_called_once_with("N-1001", "בור ענק בכביש")
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["tool_choice"], "required")

    def test_request_id_is_limited_to_the_open_requests(self) -> None:
        tool = tools._tool_definitions(["N-1001"])[1]["function"]

        self.assertEqual(
            tool["parameters"]["properties"]["request_id"]["enum"], ["N-1001"]
        )
        self.assertFalse(tool["parameters"]["additionalProperties"])

    def test_opens_a_new_request_when_the_llm_fails(self) -> None:
        self.storage.find_open_requests.return_value = [OPEN_REQUEST]
        client = _client_choosing("open_request", {"reason": "x"})
        client.chat.completions.create.side_effect = OpenAIError("down")
        with patch.object(tools, "get_client", return_value=client):
            result = tools.submit(ANALYSIS, "הרצל 12")

        self.assertEqual(result.action, "opened")

    def test_opens_a_new_request_when_linking_fails(self) -> None:
        self.storage.find_open_requests.return_value = [OPEN_REQUEST]
        self.storage.add_report.side_effect = self.storage.RequestNotFoundError("N-9")
        client = _client_choosing(
            "link_to_request", {"request_id": "N-9", "reason": "x"}
        )
        with patch.object(tools, "get_client", return_value=client):
            result = tools.submit(ANALYSIS, "הרצל 12")

        self.assertEqual(result.action, "opened")


if __name__ == "__main__":
    unittest.main()
