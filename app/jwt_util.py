"""JWT creation and verification for handoff links.

The token encodes the phone number (``sub``) and the session id (``sid``).
The web app that receives the link calls ``GET /api/context?t=...`` to
exchange it for the full conversation history and session state.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

import jwt
from jwt.exceptions import ExpiredSignatureError, InvalidTokenError

from .config import Settings


class HandoffTokenError(Exception):
    """Raised when a handoff token is missing, malformed, expired or invalid."""


def token_prefix(token: str) -> str:
    """Return the first 8 chars of a token, for safe logging only.

    Never log full tokens. Use this whenever you need to reference a token
    in a log line.
    """
    if not token:
        return "<empty>"
    return token[:8]


def create_handoff_token(
    settings: Settings,
    phone_number: str,
    session_id: str,
    *,
    extra_claims: Optional[Dict[str, Any]] = None,
    ttl_seconds: Optional[int] = None,
) -> str:
    """Return a signed JWT for the given phone session.

    ``phone_number`` becomes the ``sub`` claim; ``session_id`` becomes ``sid``.
    ``iat``/``exp``/``jti`` are added automatically.
    """
    if not settings.jwt_secret:
        raise HandoffTokenError(
            "JWT_SECRET is not configured; cannot sign handoff links."
        )
    if not phone_number:
        raise HandoffTokenError("phone_number is required to mint a handoff token")

    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else settings.jwt_ttl_seconds
    payload: Dict[str, Any] = {
        "sub": phone_number,
        "sid": session_id,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def build_handoff_url(settings: Settings, token: str) -> str:
    """Append the token to ``HANDOFF_BASE_URL`` under the configured param."""
    sep = "&" if "?" in settings.handoff_base_url else "?"
    return f"{settings.handoff_base_url}{sep}{settings.handoff_token_param}={token}"


def verify_handoff_token(settings: Settings, token: str) -> Dict[str, Any]:
    """Decode and verify a handoff JWT.

    Raises :class:`HandoffTokenError` on any failure so callers can map it
    to a 401/400 without importing PyJWT's exception hierarchy.

    Note: this only verifies the signature and claims. Callers must ALSO
    confirm the token is registered in the :class:`~app.store.SessionStore`
    (i.e. it was actually minted by us, not just any JWT signed with the
    same secret) before serving context.
    """
    if not settings.jwt_secret:
        raise HandoffTokenError("JWT_SECRET is not configured.")
    if not token:
        raise HandoffTokenError("Token is required.")
    try:
        decoded = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except ExpiredSignatureError as exc:
        raise HandoffTokenError("Handoff token has expired.") from exc
    except InvalidTokenError as exc:
        raise HandoffTokenError(f"Invalid handoff token: {exc}") from exc

    if not decoded.get("sub"):
        raise HandoffTokenError("Token is missing the 'sub' (phone number) claim.")
    return decoded
