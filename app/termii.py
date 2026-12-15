"""Termii WhatsApp client.

Implements the documented Termii send endpoint:

* ``POST {base_url}/api/sms/send``
* JSON body: ``{to, from, sms, type:"plain", channel:"whatsapp", api_key}``

Reference: https://developers.termii.com/messaging-api
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


class TermiiError(Exception):
    """Raised when Termii rejects an outbound message."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, payload: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class TermiiClient:
    """Thin async client over the Termii send API."""

    def __init__(self, settings: Settings, *, client: Optional[httpx.AsyncClient] = None) -> None:
        self._settings = settings
        self._client = client  # injected for tests; created lazily otherwise
        self._owns_client = client is None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._settings.termii_send_timeout_seconds)
            self._owns_client = True
        return self._client

    async def send_whatsapp(
        self,
        to: str,
        sms: str,
        *,
        from_: Optional[str] = None,
        media: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Send a WhatsApp conversational text message.

        Returns the parsed Termii response body. Raises :class:`TermiiError`
        on network failure or non-2xx response.
        """
        if not to:
            raise TermiiError("'to' (destination phone) is required")
        if not sms:
            raise TermiiError("'sms' (message text) is required")

        body: Dict[str, Any] = {
            "to": to,
            "from": from_ or self._settings.termii_sender_id,
            "sms": sms,
            "type": self._settings.termii_message_type,
            "channel": self._settings.termii_channel,
            "api_key": self._settings.termii_api_key,
        }
        if media:
            body["media"] = media

        url = f"{self._settings.termii_base_url.rstrip('/')}/api/sms/send"
        client = await self._get_client()
        try:
            resp = await client.post(url, json=body)
        except httpx.HTTPError as exc:
            logger.error("Termii request failed: %s", exc)
            raise TermiiError(f"Termii request failed: {exc}") from exc

        try:
            data = resp.json()
        except ValueError:
            data = {"raw": resp.text}

        if resp.status_code >= 400:
            logger.error("Termii non-2xx %s: %s", resp.status_code, data)
            raise TermiiError(
                f"Termii returned HTTP {resp.status_code}",
                status_code=resp.status_code,
                payload=data,
            )

        # Termii sometimes returns 200 with {"code": "ok"} but the docs note
        # other codes are possible; surface anything that doesn't look right.
        code = data.get("code") if isinstance(data, dict) else None
        if code and str(code).lower() not in {"ok", "success", "queued", "sent"}:
            logger.warning("Termii non-ok code %r: %s", code, data)

        return data

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
