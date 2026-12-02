"""API keys (stored hashed) and per-key rate limiting.

Keys are configured as SHA-256 digests, never in clear text:

* ``PFO_API_KEYS="ops:<sha256hex>,dashboard:<sha256hex>"`` (name:digest pairs), and/or
* ``API_KEY=<clear key>`` for local development (hashed at start-up, never stored).

No key configured -> every protected route answers 503 (fail closed). Digests are
compared in constant time. ``pfo-api-key`` prints a new random key and its digest.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def configured_keys() -> dict[str, str]:
    """digest -> key name."""
    out: dict[str, str] = {}
    for item in filter(None, (s.strip() for s in os.getenv("PFO_API_KEYS", "").split(","))):
        name, _, dig = item.partition(":")
        if len(dig) == 64:
            out[dig.lower()] = name or "key"
    if os.getenv("API_KEY"):
        out[digest(os.environ["API_KEY"])] = "env"
    return out


@dataclass
class TokenBucket:
    rate: float
    burst: float
    tokens: dict[str, float] = field(default_factory=dict)
    stamp: dict[str, float] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def allow(self, who: str) -> bool:
        now = time.monotonic()
        with self.lock:
            t = min(self.burst, self.tokens.get(who, self.burst) + (now - self.stamp.get(who, now)) * self.rate)
            self.stamp[who] = now
            if t < 1.0:
                self.tokens[who] = t
                return False
            self.tokens[who] = t - 1.0
            return True


class Authenticator:
    def __init__(self, rate: float = 50.0, burst: float = 100.0) -> None:
        self.bucket = TokenBucket(rate, burst)

    async def __call__(self, request: Request, key: str | None = Security(_header)) -> str:
        keys = configured_keys()
        if not keys:
            raise HTTPException(503, "No API key is configured on the server (set PFO_API_KEYS or API_KEY).")
        if key is None:
            raise HTTPException(401, "Missing API key. Pass the X-API-Key header.")
        d = digest(key)
        name = next((n for dig, n in keys.items() if hmac.compare_digest(dig, d)), None)
        if name is None:
            raise HTTPException(401, "Invalid API key.")
        if not self.bucket.allow(name):
            raise HTTPException(429, "Rate limit exceeded.", headers={"Retry-After": "1"})
        request.state.key_name = name
        return name


def new_key_cli() -> None:  # pragma: no cover - CLI
    k = secrets.token_urlsafe(32)
    print(f"key:    {k}\nsha256: {digest(k)}\nset    PFO_API_KEYS=<name>:{digest(k)}  (keep the key itself secret)")
