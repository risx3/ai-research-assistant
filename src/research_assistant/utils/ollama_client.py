"""Thin wrapper around the Ollama Python client for text generation and embeddings."""

import json
import re
from typing import Any

import ollama

from research_assistant.config import config


class OllamaClient:
    """Synchronous client for Ollama LLM and embedding models."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or config.ollama_model
        self.embedding_model = config.embedding_model
        self.client = ollama.Client(host=base_url or config.ollama_base_url)

    def generate(self, prompt: str, system: str = "", temperature: float = 0.3) -> str:
        """Send a chat prompt and return the model's text response."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature},
        )
        return response.message.content.strip()

    def generate_json(self, prompt: str, system: str = "") -> dict[str, Any]:
        """Send a prompt and return a parsed JSON dict.

        Uses Ollama's ``format="json"`` mode to constrain output at the grammar
        level.  Falls back to a regex extraction if the model still wraps the
        payload in markdown fences.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat(
            model=self.model,
            messages=messages,
            format="json",
            options={"temperature": 0.1},
        )
        raw = response.message.content.strip()
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                return json.loads(m.group())
            raise

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for the given text."""
        response = self.client.embeddings(model=self.embedding_model, prompt=text)
        return response.embedding

    def is_available(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            self.client.list()
            return True
        except Exception:
            return False
