"""Termii WhatsApp client (WhatsApp Free Form API).

Implements the documented Termii outbound endpoint:

* ``POST {TERMII_BASE_URL}/api/whatsapp/freeform``
* JSON body: ``{device_id, phone_number, content, preview_url, api_key}``
* Success: ``{"code": "ok", "message_id": "sig_...", ...}``

Reference: https://developers.termii.com (WhatsApp → Free Form Messages).

Notes on the Termii WhatsApp surface (do not invent fields):
* There is NO URL/CTA button type on this endpoint. Interactive messages
  support only reply buttons and lists, so links are sent as plain text
  with ``preview_url: true`` to get the WhatsApp link preview card.
* The inbound webhook also delivers delivery reports and
  ``{"type": "device_status"}`` events; those are filtered in
  :mod:`app.main`, not here.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


class TermiiError(Exception):
    """Raised when Termii rejects an outbound message."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class TermiiClient:
    """Thin async client over the Termii WhatsApp Free Form API."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._settings = settings
        self._client = client  # injected for tests; created lazily otherwise
        self._owns_client = client is None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._settings.termii_send_timeout_seconds
            )
            self._owns_client = True
        return self._client

    async def send_whatsapp(
        self,
        to: str,
        text: str,
        *,
        preview_url: bool = False,
    ) -> Dict[str, Any]:
        """Send a WhatsApp conversational (free-form) text message.

        Works inside the 24h customer-service window. Returns the parsed
        Termii response body. Raises :class:`TermiiError` if
        ``TERMII_DEVICE_ID`` is empty, on network errors, on HTTP >= 400,
        or on a 200 whose ``code`` is present and not ``"ok"``.
        """
        if not to:
            raise TermiiError("'to' (destination phone) is required")
        if not text:
            raise TermiiError("'text' (message content) is required")

        payload: Dict[str, Any] = {
            "phone_number": to,
            "content": text,
            "preview_url": bool(preview_url),
        }
        return await self._post_freeform(payload)

    async def send_whatsapp_cta(
        self,
        to: str,
        body: str,
        url: str,
    ) -> Dict[str, Any]:
        """Send a CTA message containing the signed handoff URL.

        Termii has no URL/CTA button type on the free-form endpoint, so the
        link goes out as plain text with ``preview_url=true`` (WhatsApp
        renders the link preview card the user can tap).
        """
        if not url:
            raise TermiiError("'url' (handoff link) is required")
        text = f"{body}\n{url}" if body else url
        return await self.send_whatsapp(to, text, preview_url=True)

    async def _post_freeform(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST to /api/whatsapp/freeform and return the parsed response.

        Merges ``device_id`` and ``api_key`` here so callers cannot forget
        them. Never logs the api_key.
        """
        if not self._settings.termii_device_id:
            raise TermiiError(
                "TERMII_DEVICE_ID is empty — cannot send WhatsApp free-form "
                "messages. Set it on the Termii dashboard (WhatsApp device id)."
            )

        url = f"{self._settings.termii_base_url.rstrip('/')}/api/whatsapp/freeform"
        body: Dict[str, Any] = {
            "device_id": self._settings.termii_device_id,
            "api_key": self._settings.termii_api_key,
            **payload,
        }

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
            # Log the response body (never the api_key — it is not in `data`,
            # it is only in the request body which we never log).
            logger.error("Termii HTTP %s: %s", resp.status_code, data)
            raise TermiiError(
                f"Termii returned HTTP {resp.status_code}",
                status_code=resp.status_code,
                payload=data,
            )

        # A 200 whose `code` is present and not "ok" is a failure too.
        code = data.get("code") if isinstance(data, dict) else None
        if code is not None and str(code).lower() != "ok":
            logger.error("Termii code=%r (HTTP 200): %s", code, data)
            raise TermiiError(
                f"Termii rejected the message (code={code})",
                status_code=resp.status_code,
                payload=data,
            )

        return data

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
