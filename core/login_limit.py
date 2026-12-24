from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Deque, Dict

WINDOW_S = 15 * 60
MAX_FAILURES = 5
_FAILURES: Dict[str, Deque[float]] = defaultdict(deque)


def _prune(username: str, now: float) -> None:
    q = _FAILURES[username]
    while q and now - q[0] > WINDOW_S:
        q.popleft()


def too_many_failures(username: str) -> bool:
    now = time.time()
    _prune(username, now)
    return len(_FAILURES[username]) >= MAX_FAILURES


def record_failure(username: str) -> None:
    now = time.time()
    _prune(username, now)
    _FAILURES[username].append(now)


def clear_failures(username: str) -> None:
    _FAILURES.pop(username, None)