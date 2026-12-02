import unittest
from datetime import datetime
from unittest.mock import patch

from nativ.conversation import MAX_FOLLOW_UPS, combine_messages, next_turn
from nativ.models import RequestAnalysis
from nativ.routing import RoutingResult
from nativ.ui import current_request_messages, format_routing


def _analysis(*missing: str) -> RequestAnalysis:
    return RequestAnalysis(
        address=None if "address" in missing else "הדקל 3",
        incident_type=None if "incident_type" in missing else "water",
        summary="נזילה",
        urgency=None if "details" in missing else "medium",
        urgency_reason=None,
        missing_fields=list(missing),
    )


class NextTurnTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime.now().astimezone()

    def test_asks_for_address_when_address_is_missing(self) -> None:
        with patch(
            "nativ.conversation.analyze_request", return_value=_analysis("address")
        ):
            turn = next_turn(["יש נזילה גדולה"], self.now)

        self.assertIn("רחוב ומספר", turn.question)
        self.assertFalse(turn.complete)

    def test_asks_for_details_before_address(self) -> None:
        analysis = _analysis("address", "incident_type", "details")
        with patch("nativ.conversation.analyze_request", return_value=analysis):
            turn = next_turn(["תטפלו בזה"], self.now)

        self.assertIn("מה בדיוק הבעיה", turn.question)

    def test_submits_when_nothing_is_missing(self) -> None:
        with (
            patch("nativ.conversation.analyze_request", return_value=_analysis()),
            patch("nativ.conversation.submit", return_value="submitted") as submit,
            patch("nativ.conversation.route", return_value=None),
        ):
            turn = next_turn(["יש נזילה", "הדקל 3"], self.now)

        self.assertIsNone(turn.question)
        self.assertTrue(turn.complete)
        self.assertEqual(turn.submission, "submitted")
        self.assertEqual(submit.call_args.args[1], "הדקל 3")

    def test_misspelled_street_is_corrected_before_submitting(self) -> None:
        analysis = _analysis().model_copy(update={"address": "רחוב הדקלל 3"})
        with (
            patch("nativ.conversation.analyze_request", return_value=analysis),
            patch("nativ.conversation.submit") as submit,
            patch("nativ.conversation.route", return_value=None),
        ):
            turn = next_turn(["יש נזילה ברחוב הדקלל 3"], self.now)

        self.assertEqual(turn.analysis.address, "הדקל 3")
        self.assertEqual(submit.call_args.args[1], "הדקל 3")

    def test_asks_again_when_street_does_not_exist(self) -> None:
        analysis = _analysis().model_copy(update={"address": "שדרות הכרמל 4"})
        with (
            patch("nativ.conversation.analyze_request", return_value=analysis),
            patch("nativ.conversation.submit") as submit,
            patch("nativ.conversation.route", return_value=None),
        ):
            turn = next_turn(["נזילה בשדרות הכרמל 4"], self.now)

        self.assertIn("שדרות הכרמל", turn.question)
        self.assertFalse(turn.complete)
        submit.assert_not_called()

    def test_stops_asking_after_max_follow_ups(self) -> None:
        messages = ["יש נזילה"] + ["לא יודעת"] * MAX_FOLLOW_UPS
        with patch(
            "nativ.conversation.analyze_request", return_value=_analysis("address")
        ):
            turn = next_turn(messages, self.now)

        self.assertIsNone(turn.question)
        self.assertFalse(turn.complete)

    def test_all_resident_messages_are_sent_to_the_analysis(self) -> None:
        with (
            patch(
                "nativ.conversation.analyze_request", return_value=_analysis()
            ) as analyze,
            patch("nativ.conversation.submit"),
            patch("nativ.conversation.route", return_value=None),
        ):
            next_turn(["יש נזילה גדולה", " הדקל 3 "], self.now)

        self.assertEqual(analyze.call_args.args[0].text, "יש נזילה גדולה\nהדקל 3")

    def test_combine_messages_skips_blank_messages(self) -> None:
        self.assertEqual(combine_messages(["א", "  ", "ב"]), "א\nב")


class CurrentRequestMessagesTests(unittest.TestCase):
    def test_collects_resident_messages_of_the_open_request(self) -> None:
        history = [
            {"role": "user", "content": "יש נזילה"},
            {"role": "assistant", "content": "איפה בדיוק נמצא המפגע?"},
        ]

        self.assertEqual(
            current_request_messages(history, "הדקל 3"), ["יש נזילה", "הדקל 3"]
        )

    def test_new_request_starts_after_a_final_summary(self) -> None:
        history = [
            {"role": "user", "content": "נזילה בהדקל 3"},
            {
                "role": "assistant",
                "content": "תודה! פתחנו פנייה חדשה, מספר N-1005.\n\nכתובת: הדקל 3",
            },
        ]

        self.assertEqual(current_request_messages(history, "פנס שבור"), ["פנס שבור"])

    def test_reads_text_from_structured_content(self) -> None:
        history = [{"role": "user", "content": [{"type": "text", "text": "יש נזילה"}]}]

        self.assertEqual(current_request_messages(history, "הדקל 3")[0], "יש נזילה")


class FormatRoutingTests(unittest.TestCase):
    def test_department_name_follows_hebrew_grammar(self) -> None:
        vet = RoutingResult("השירות הווטרינרי", "פגר", [])
        parks = RoutingResult("מחלקת גינון ונוף", "ספסל", [])

        self.assertEqual(format_routing(vet), "הפנייה הועברה לשירות הווטרינרי.")
        self.assertEqual(format_routing(parks), "הפנייה הועברה למחלקת גינון ונוף.")


if __name__ == "__main__":
    unittest.main()
