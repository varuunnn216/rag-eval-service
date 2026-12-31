"""On-disk cache of model responses, so repeating an evaluation costs nothing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional


class ResponseCache:
    """
    One JSON file per response, named by a hash of everything that shapes the response:
    model, system prompt, temperature, output token limit and prompt.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @staticmethod
    def key(
        *, model: str, system_prompt: str, temperature: float, max_output_tokens: int, prompt: str
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "system_prompt": system_prompt,
                "temperature": float(temperature),
                "max_output_tokens": max_output_tokens,
                "prompt": prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Return the stored response, or None if it is missing or unreadable."""
        try:
            entry = json.loads((self.directory / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return entry if isinstance(entry, dict) and isinstance(entry.get("text"), str) else None

    def put(self, key: str, response: Dict[str, Any]) -> None:
        """Store `response`. Written to a temporary file first, so a crash can't leave half an entry."""
        self.directory.mkdir(parents=True, exist_ok=True)
        entry = {**response, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(entry, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, self.directory / f"{key}.json")
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
