"""Accès au LLM local (Ollama). Aucune donnée ne quitte l'ordinateur.

Réglages dans .env (valeurs par défaut entre parenthèses) :
    OLLAMA_MODEL (qwen2.5:7b)
    OLLAMA_URL   (http://localhost:11434)

Pour les tests, FakeLLM remplace Ollama par des réponses écrites à l'avance.
"""

import json
import os
from collections.abc import Callable

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv absent : on lit seulement les variables d'environnement
    pass

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class OllamaLLM:
    def __init__(self, model: str | None = None, url: str | None = None, temperature: float = 0.0,
                 timeout: int = 180):
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.url = (url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[Message], json_mode: bool = False) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature}}
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError as exc:
            raise RuntimeError(
                f"Ollama injoignable sur {self.url}. Lancez l'application Ollama "
                f"(ou `ollama serve`) puis vérifiez le modèle avec `ollama list`.") from exc
        if r.status_code == 404:
            raise RuntimeError(f"Modèle {self.model} absent : lancez `ollama pull {self.model}`.")
        r.raise_for_status()
        return r.json()["message"]["content"]


class FakeLLM:
    """LLM factice pour les tests : `respond(messages, json_mode)` renvoie la réponse."""

    def __init__(self, respond: Callable[[list[Message], bool], str]):
        self.respond = respond
        self.model = "fake"
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], json_mode: bool = False) -> str:
        self.calls.append(messages)
        return self.respond(messages, json_mode)


def parse_json(text: str) -> dict:
    """JSON renvoyé par le LLM, même entouré de texte ou de ```json ... ```."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Pas de JSON dans la réponse du LLM : {text[:200]!r}")
    return json.loads(text[start:end + 1])
