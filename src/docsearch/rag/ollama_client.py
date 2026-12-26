"""Minimal HTTP client for a local Ollama server (no LangChain abstraction)."""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)


class OllamaClient:
    """Communicates directly with Ollama's REST API (/api/tags and /api/generate)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        timeout_seconds: int = 45,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def is_available(self, timeout: float = 1.5) -> bool:
        """Check whether Ollama is reachable locally."""
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self, timeout: float = 2.0) -> list[str]:
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = resp.json().get("models", [])
                return [str(m.get("name", "")) for m in models if m.get("name")]
        except httpx.HTTPError:
            return []

    def generate(self, prompt: str, system: str) -> str:
        """Call Ollama /api/generate non-streaming and return generated response text."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 512,
            },
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = str(data.get("response", "")).strip()
            if not text:
                raise RuntimeError("Ollama returned an empty response")
            return text
