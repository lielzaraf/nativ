"""Shared connection settings for the Gemini model."""

import os

import truststore

truststore.inject_into_ssl()

from dotenv import load_dotenv
from openai import OpenAI

MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_REQUEST_TIMEOUT_SECONDS = 30
_MAX_RETRIES = 2

load_dotenv()

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Return a shared client for the Gemini OpenAI-compatible API.

    Raises:
        OpenAIError: If the client cannot be created, for example without a key.
    """
    global _client

    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("GEMINI_API_KEY"),
            base_url=_BASE_URL,
            timeout=_REQUEST_TIMEOUT_SECONDS,
            max_retries=_MAX_RETRIES,
        )
    return _client
