import hashlib
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import OpenAIError

from nativ import routing
from nativ.models import RequestAnalysis
from nativ.routing import Chunk, RoutingDecision, load_chunks


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """A deterministic stand-in for the embedding model: same text, same vector."""
    vectors = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        vectors.append([rng.uniform(-1, 1) for _ in range(16)])
    return vectors


def _analysis(summary: str) -> RequestAnalysis:
    return RequestAnalysis(
        address="הרצל 12",
        incident_type="parks",
        summary=summary,
        urgency="low",
        urgency_reason=None,
        missing_fields=[],
    )


class LoadChunksTests(unittest.TestCase):
    def test_every_paragraph_becomes_a_chunk_with_its_heading(self) -> None:
        chunks = load_chunks()

        self.assertEqual(len({c.department for c in chunks}), 7)
        self.assertTrue(all(c.department in c.text for c in chunks))
        self.assertEqual(len({c.id for c in chunks}), len(chunks))


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        routing.get_collection.cache_clear()
        self.addCleanup(routing.get_collection.cache_clear)
        embed = patch.object(routing, "_embed", side_effect=_fake_embed)
        embed.start()
        self.addCleanup(embed.stop)
        chroma = patch.object(routing, "CHROMA_PATH", Path(self.folder.name))
        chroma.start()
        self.addCleanup(chroma.stop)

    def test_the_closest_chunk_is_retrieved_first(self) -> None:
        target = load_chunks()[5]
        found = routing.retrieve_chunks(target.text)

        self.assertEqual(found[0].id, target.id)
        self.assertEqual(len(found), routing.N_SEARCH_RESULTS)
        self.assertLess(found[0].distance, found[1].distance)


class ChooseDepartmentTests(unittest.TestCase):
    def test_only_the_retrieved_chunks_are_sent_to_the_llm(self) -> None:
        parse = Mock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=RoutingDecision(
                                department="מחלקת גינון ונוף", reason="ספסל בגינה"
                            )
                        )
                    )
                ]
            )
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))
        )
        chunks = [Chunk(id="a", text="ספסלים בגינות", department="מחלקת גינון ונוף")]
        with patch.object(routing, "get_client", return_value=client):
            decision = routing.choose_department("ספסל שבור בגינה", chunks)

        self.assertEqual(decision.department, "מחלקת גינון ונוף")
        developer = parse.call_args.kwargs["messages"][0]["content"]
        self.assertIn("ספסלים בגינות", developer)
        self.assertIs(parse.call_args.kwargs["response_format"], RoutingDecision)


class RouteTests(unittest.TestCase):
    def test_failure_returns_none_instead_of_raising(self) -> None:
        with patch.object(routing, "route_text", side_effect=OpenAIError("down")):
            self.assertIsNone(routing.route(_analysis("ספסל שבור")))

    def test_empty_summary_is_not_routed(self) -> None:
        with patch.object(routing, "route_text") as route_text:
            self.assertIsNone(routing.route(_analysis("")))
        route_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
