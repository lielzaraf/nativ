"""Find the department responsible for a request with RAG over the service guide.

Offline stage: split the guide into chunks (one paragraph each, with its
department heading), embed them, and store them in a local ChromaDB collection.
Online stage: retrieve the chunks closest to the request summary, then let the
LLM choose a department using only those chunks.
"""

import hashlib
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import chromadb
from chromadb.errors import ChromaError
from openai import OpenAIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from nativ.llm import EMBEDDING_MODEL, MODEL, get_client
from nativ.models import Department, RequestAnalysis

GUIDE_PATH = Path("data/service_guide.md")
CHROMA_PATH = Path("data/chroma")
COLLECTION_NAME = "service_guide"
N_SEARCH_RESULTS = 3

_INSTRUCTIONS = """בחר את המחלקה האחראית לפנייה של התושב, רק לפי קטעי מדריך
השירותים שלמטה. שים לב לכללים שמבחינים בין מחלקות, למשל לפי המקום של המפגע.
אם הקטעים לא מכסים את הפנייה, או שהם אומרים שהיא לא באחריות העירייה, החזר
department כ-null. כתוב את reason בעברית, במשפט אחד.

קטעי מדריך השירותים:
{chunks}"""


@dataclass(frozen=True)
class Chunk:
    """One paragraph of the service guide, with its department heading.

    Attributes:
        id: A stable identifier, such as "מחלקת תברואה-1".
        text: The heading and the paragraph, as embedded and shown to the LLM.
        department: The department whose section the paragraph belongs to.
        distance: How far the chunk is from the search phrase; set by retrieval.
    """

    id: str
    text: str
    department: str
    distance: float | None = None


class RoutingDecision(BaseModel):
    """The LLM's structured answer."""

    department: Department | None
    reason: str


@dataclass(frozen=True)
class RoutingResult:
    """The chosen department and the chunks the choice was based on."""

    department: Department | None
    reason: str
    chunks: list[Chunk]


def load_chunks(path: Path = GUIDE_PATH) -> list[Chunk]:
    """Split the guide by structure: every paragraph under a "##" heading is a chunk."""
    text = path.read_text(encoding="utf-8")
    title = text.splitlines()[0].lstrip("# ").strip()
    chunks = []
    for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        department, _, body = section.partition("\n")
        department = department.strip()
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        for index, paragraph in enumerate(paragraphs):
            chunks.append(
                Chunk(
                    id=f"{department}-{index}",
                    text=f"{title}\n{department}\n{paragraph}",
                    department=department,
                )
            )
    return chunks


def _embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding per text, from Gemini's embedding model."""
    response = get_client().embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def _guide_hash(path: Path) -> str:
    """Identify the guide's content and the embedding model, to know when to rebuild."""
    data = path.read_bytes() + EMBEDDING_MODEL.encode()
    return hashlib.sha256(data).hexdigest()[:16]


@cache
def get_collection() -> chromadb.Collection:
    """Return the collection, rebuilding it when the guide has changed (offline stage)."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    guide_hash = _guide_hash(GUIDE_PATH)
    collection = client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )
    if (collection.metadata or {}).get("guide_hash") == guide_hash:
        return collection

    client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"guide_hash": guide_hash},
    )
    chunks = load_chunks(GUIDE_PATH)
    collection.add(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=_embed([chunk.text for chunk in chunks]),
        metadatas=[{"department": chunk.department} for chunk in chunks],
    )
    return collection


def retrieve_chunks(query: str, n_results: int = N_SEARCH_RESULTS) -> list[Chunk]:
    """Return the chunks closest in meaning to the search phrase, closest first."""
    res = get_collection().query(query_embeddings=_embed([query]), n_results=n_results)
    return [
        Chunk(id=chunk_id, text=text, department=meta["department"], distance=distance)
        for chunk_id, text, meta, distance in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


def choose_department(query: str, chunks: list[Chunk]) -> RoutingDecision:
    """Ask the LLM to pick a department using only the retrieved chunks."""
    retrieved = "\n\n---\n\n".join(chunk.text for chunk in chunks)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "developer", "content": _INSTRUCTIONS.format(chunks=retrieved)},
        {"role": "user", "content": query},
    ]
    completion = get_client().chat.completions.parse(
        model=MODEL,
        messages=messages,
        response_format=RoutingDecision,
        temperature=0,
    )
    decision = completion.choices[0].message.parsed
    if decision is None:
        raise ValueError("The model returned no routing decision")
    return decision


def route_text(query: str) -> RoutingResult:
    """Run the online stage: retrieve, augment the context, and generate a decision."""
    chunks = retrieve_chunks(query)
    decision = choose_department(query, chunks)
    return RoutingResult(decision.department, decision.reason, chunks)


def route(analysis: RequestAnalysis) -> RoutingResult | None:
    """Find the department for a complete request, or None if routing fails.

    The search phrase is the request summary: it already stands on its own,
    unlike the resident's last message.
    """
    query = analysis.summary or ""
    if not query.strip():
        return None
    try:
        return route_text(query)
    except (
        OpenAIError,
        ValidationError,
        ValueError,
        ChromaError,
        IndexError,
        KeyError,
    ):
        return None


if __name__ == "__main__":
    get_collection()
    print(f"Indexed {len(load_chunks())} chunks into {CHROMA_PATH}/{COLLECTION_NAME}")
