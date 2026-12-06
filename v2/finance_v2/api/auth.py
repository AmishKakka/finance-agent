"""Bearer auth for the KiteBrief proxy, plus an optional App Check presence check.

Token verification stays in KiteBrief. This service compares a shared key with
hmac.compare_digest and, when asked, only checks that the App Check header is
non-empty. An empty FINANCE_V2_API_KEY in auth_mode=dev allows local runs.
"""

from __future__ import annotations

import hmac

from fastapi import Request

from ..config import Settings


def _matches(supplied: str, expected: str) -> bool:
    if not expected or not supplied:
        return False
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def authorize(request: Request, settings: Settings) -> str | None:
    """Return an error message, or None when the request may proceed."""
    if settings.require_app_check:
        app_check = request.headers.get("x-firebase-appcheck", "").strip()
        if not app_check:
            return "App Check token required"
    if not settings.auth_required:
        return None
    header = request.headers.get("authorization", "")
    supplied = ""
    if header.lower().startswith("bearer "):
        supplied = header[7:].strip()
    if not supplied:
        supplied = request.headers.get("x-finance-v2-key", "").strip()
    if _matches(supplied, settings.api_key):
        return None
    return "Invalid API key"
