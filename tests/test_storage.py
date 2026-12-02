import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nativ import storage
from nativ.storage import RequestNotFoundError, check_address

STREETS = ("הרצל", "ביאליק", "בן גוריון", "ז'בוטינסקי", "הרב קוק")


class CheckAddressTests(unittest.TestCase):
    def test_street_prefix_is_removed(self) -> None:
        check = check_address("רחוב הרצל 12", STREETS)

        self.assertTrue(check.valid)
        self.assertEqual(check.address, "הרצל 12")

    def test_city_after_comma_is_ignored(self) -> None:
        self.assertEqual(
            check_address("רח' הרב קוק 3, תל אביב", STREETS).address, "הרב קוק 3"
        )

    def test_misspelled_street_is_corrected(self) -> None:
        check = check_address("ביאלק 8", STREETS)

        self.assertEqual(check.address, "ביאליק 8")
        self.assertTrue(check.corrected)

    def test_unknown_street_is_reported(self) -> None:
        check = check_address("Herzl 20", STREETS)

        self.assertFalse(check.valid)
        self.assertEqual(check.unknown_street, "Herzl")

    def test_junction_forms_give_the_same_address(self) -> None:
        first = check_address("צומת ז'בוטינסקי ובן גוריון", STREETS).address
        second = check_address("ז׳בוטינסקי פינת בן גוריון", STREETS).address

        self.assertEqual(first, second)


class RequestStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "requests.json"
        seed = Path(self.folder.name) / "seed.json"
        seed.write_text(
            json.dumps(
                [
                    {
                        "request_id": "N-1001",
                        "address": "הרצל 12",
                        "incident_type": "roads",
                        "summary": "בור בכביש",
                        "urgency": "high",
                        "status": "open",
                        "created_at": "2026-11-30T08:15:00+02:00",
                        "reports": ["בור בכביש"],
                    },
                    {
                        "request_id": "N-1002",
                        "address": "הרצל 12",
                        "incident_type": "lighting",
                        "summary": "פנס כבוי",
                        "urgency": "medium",
                        "status": "closed",
                        "created_at": "2026-11-20T08:15:00+02:00",
                        "reports": ["פנס כבוי"],
                    },
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        patcher = patch.object(storage, "SEED_REQUESTS_PATH", seed)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.folder.cleanup)

    def test_only_open_requests_at_the_address_are_found(self) -> None:
        found = storage.find_open_requests("הרצל 12", self.path)

        self.assertEqual([r.request_id for r in found], ["N-1001"])

    def test_new_request_gets_the_next_id_and_is_saved(self) -> None:
        created = storage.create_request(
            "ביאליק 8", "water", "נזילה", "medium", path=self.path
        )

        self.assertEqual(created.request_id, "N-1003")
        self.assertEqual(len(storage.load_requests(self.path)), 3)

    def test_report_is_added_to_an_open_request(self) -> None:
        updated = storage.add_report("N-1001", "בור ענק", self.path)

        self.assertEqual(updated.reports, ["בור בכביש", "בור ענק"])

    def test_closed_request_cannot_get_reports(self) -> None:
        with self.assertRaises(RequestNotFoundError):
            storage.add_report("N-1002", "פנס כבוי", self.path)


if __name__ == "__main__":
    unittest.main()
