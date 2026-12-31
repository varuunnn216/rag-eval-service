"""Wait and retry when Gemini is rate limited (429) or overloaded (503)."""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Callable, Dict, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS = frozenset({429, 503})
EVAL_TRIES = 4
# Together these outlast a per-minute quota window.
_WAITS = (5.0, 20.0, 60.0)
_MAX_WAIT = 90.0
_RETRY_DELAY_RE = re.compile(r"retryDelay\W+(\d+(?:\.\d+)?)s")
# A quota that resets once a day, such as "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
_PER_DAY_QUOTA_RE = re.compile(r"PerDay")

# Fewest seconds between two requests to a model whose name contains the key: 8 a minute.
MIN_SECONDS_BETWEEN_REQUESTS: Dict[str, float] = {"flash-lite": 60.0 / 8}
_last_request: Dict[str, float] = {}
_spacing_lock = threading.Lock()


def wait_for_turn(model: str) -> None:
    """Sleep until `model` may be sent another request, so a quota per minute is never hit."""
    gap = next((s for part, s in MIN_SECONDS_BETWEEN_REQUESTS.items() if part in model), 0.0)
    if not gap:
        return
    with _spacing_lock:
        now = time.monotonic()
        last = _last_request.get(model)
        wait = 0.0 if last is None else max(0.0, last + gap - now)
        if wait:
            time.sleep(wait)
        _last_request[model] = now + wait


def _not_worth_retrying(exc: BaseException) -> Optional[str]:
    """Why waiting a minute or so can't help with this 429, or None if it might."""
    text = str(exc)
    if _PER_DAY_QUOTA_RE.search(text):
        return "a daily quota is used up"
    asked = _RETRY_DELAY_RE.search(text)
    if asked and float(asked.group(1)) > _MAX_WAIT:
        return f"Gemini asks to wait {float(asked.group(1)):.0f}s, more than {_MAX_WAIT:.0f}s"
    return None


def status_code(exc: Optional[BaseException]) -> Optional[int]:
    """HTTP status of a Gemini SDK or urllib error, looking through wrapped exceptions."""
    while exc is not None:
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            return code
        exc = exc.__cause__
    return None


def call_with_retries(call: Callable[[], T], tries: int = 1) -> T:
    """
    Run `call`, waiting and trying again on 429 and 503, up to `tries` times in total.
    A 429 for a daily quota, or one asking to wait over 90 seconds, is raised at once.
    Any other error, or the last one, is raised unchanged.
    """
    for attempt in range(1, tries + 1):
        try:
            return call()
        except Exception as exc:
            code = status_code(exc)
            if code not in RETRYABLE_STATUS or attempt == tries:
                raise
            reason = _not_worth_retrying(exc) if code == 429 else None
            if reason:
                logger.warning("Gemini returned 429 and %s; not retrying.", reason)
                raise
            wait = _WAITS[min(attempt, len(_WAITS)) - 1]
            asked = _RETRY_DELAY_RE.search(str(exc))
            if asked:
                wait = min(_MAX_WAIT, max(wait, float(asked.group(1)) + 1.0))
            logger.warning("Gemini returned %s; waiting %.0fs before try %d of %d.", code, wait, attempt + 1, tries)
            time.sleep(wait)
    raise ValueError("tries must be at least 1")
