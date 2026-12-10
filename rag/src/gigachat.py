"""Минимальный клиент GigaChat-2 для RAG-агента."""
from __future__ import annotations

import json
import os
import ssl
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


class GigaChatClient:
    model = "GigaChat-2"

    def __init__(self, root: Path = ROOT) -> None:
        self.env_path = root / ".env"
        self.settings = {**dotenv_values(self.env_path), **os.environ}
        self.token: str | None = self.settings.get("GIGACHAT_ACCESS_TOKEN")
        self.tls = ssl.create_default_context()
        self.total_tokens = 0

        cert_path = root / "gigachat-ca.pem"
        if cert_path.is_file():
            self.tls.load_verify_locations(cafile=str(cert_path))

    def _request(self, url: str, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        req = Request(url, body, {"Accept": "application/json", **headers})
        with urlopen(req, context=self.tls, timeout=30) as resp:
            return json.load(resp)

    def _refresh_token(self) -> None:
        key = self.settings.get("GIGACHAT_AUTH_KEY")
        if not key:
            raise RuntimeError("Не задан GIGACHAT_AUTH_KEY в .env или переменных окружения.")
        scope = self.settings.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        data = self._request(
            "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
            urlencode({"scope": scope}).encode(),
            {
                "Authorization": "Basic " + key.removeprefix("Basic "),
                "RqUID": str(uuid4()),
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        self.token = data["access_token"]

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": 1500,
                "messages": messages,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        for attempt in range(2):
            if not self.token:
                self._refresh_token()
            try:
                resp = self._request(
                    "https://api.giga.chat/v1/chat/completions",
                    body,
                    {
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                )
                content = resp["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("GigaChat-2 вернул пустой ответ.")
                self.total_tokens += int((resp.get("usage") or {}).get("total_tokens") or 0)
                return content
            except HTTPError as err:
                if err.code != 401 or attempt:
                    raise
                self.token = None
        raise RuntimeError("Не удалось получить ответ от GigaChat-2.")
