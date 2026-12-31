"""Wait and retry when Gemini is rate limited (429) or overloaded (503)."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS = frozenset({429, 503})
EVAL_TRIES = 4
# Together these outlast a per-minute quota window.
_WAITS = (5.0, 20.0, 60.0)
_MAX_WAIT = 90.0
_RETRY_DELAY_RE = re.compile(r"retryDelay\W+(\d+(?:\.\d+)?)s")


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
    Any other error, or the last one, is raised unchanged.
    """
    for attempt in range(1, tries + 1):
        try:
            return call()
        except Exception as exc:
            code = status_code(exc)
            if code not in RETRYABLE_STATUS or attempt == tries:
                raise
            wait = _WAITS[min(attempt, len(_WAITS)) - 1]
            asked = _RETRY_DELAY_RE.search(str(exc))
            if asked:
                wait = min(_MAX_WAIT, max(wait, float(asked.group(1)) + 1.0))
            logger.warning("Gemini returned %s; waiting %.0fs before try %d of %d.", code, wait, attempt + 1, tries)
            time.sleep(wait)
    raise ValueError("tries must be at least 1")
