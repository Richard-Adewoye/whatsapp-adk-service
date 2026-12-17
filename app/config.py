"""Application configuration loaded from environment variables.

All secrets and deployment-specific values live here so the rest of the
package never touches ``os.environ`` directly.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Required environment variable {name!r} is not set. "
            "Copy .env.example to .env and fill it in."
        )
    return value


@dataclass(frozen=True)
class Settings:
    # --- Termii -----------------------------------------------------------
    termii_api_key: str
    # Per-account: there is no safe universal default (it differs per
    # region/account), so this is required for sending. Warned at startup.
    termii_base_url: str = ""
    # WhatsApp device id from the Termii dashboard (free-form sends are
    # addressed to a device, not a sender id).
    termii_device_id: str = ""
    termii_send_timeout_seconds: float = 15.0

    # --- Webhook auth -----------------------------------------------------
    # OPTIONAL bearer token that Termii (or your proxy) may send in the
    # Authorization header to POST /webhook/termii. Empty = check disabled
    # (default, because Termii webhooks do not send custom headers).
    webhook_bearer_token: str = ""
    # Path secret appended to the webhook URL: /webhook/termii/<secret>.
    # Compared with hmac.compare_digest. Empty = the plain
    # /webhook/termii route works; when set, the plain route 404s and the
    # {secret} route requires an exact match.
    webhook_path_secret: str = ""

    # --- OpenRouter / LiteLLM --------------------------------------------
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "google/gemini-2.5-flash"
    openrouter_site_url: str = "https://example.com"
    openrouter_app_name: str = "whatsapp-adk-service"

    # --- CORS -------------------------------------------------------------
    # Comma-separated list of allowed origins, or "*" for any.
    cors_origins: str = "*"

    # --- Agent / sessions -------------------------------------------------
    adk_app_name: str = "whatsapp_assistant"
    agent_max_iters: int = 6  # safety cap on ADK agent loops

    # --- JWT handoff link -------------------------------------------------
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_ttl_seconds: int = 3600  # 1 hour (web app step can take a while)
    handoff_base_url: str = "https://app.example.com/handoff"
    # Query param name appended to handoff_base_url that carries the token.
    handoff_token_param: str = "t"

    # --- Business identity ------------------------------------------------
    # Public WhatsApp business number, digits only, shown to the web app
    # via /api/context ("wa_number") so it can display "continue the chat
    # on WhatsApp with +234...".
    whatsapp_business_number: str = ""

    # --- Dedupe -----------------------------------------------------------
    dedupe_ttl_seconds: int = 86400  # 24h lazy eviction for seen message ids

    # --- Misc -------------------------------------------------------------
    log_level: str = "INFO"
    max_history_messages: int = 50  # cap stored per phone session

    @property
    def webhook_bearer_enabled(self) -> bool:
        return bool(self.webhook_bearer_token)

    @property
    def webhook_path_secret_enabled(self) -> bool:
        return bool(self.webhook_path_secret)

    @property
    def cors_origin_list(self) -> list[str]:
        items = [o.strip() for o in (self.cors_origins or "").split(",") if o.strip()]
        return items or ["*"]

    @property
    def wa_number_digits(self) -> str:
        """What app business number, digits only (for /api/context)."""
        return "".join(ch for ch in (self.whatsapp_business_number or "") if ch.isdigit())


def log_startup_warnings(settings: Settings) -> None:
    """Warn at startup about optional-but-recommended config that is missing."""
    if not settings.termii_api_key:
        logger.warning("TERMII_API_KEY is empty — Termii sends will fail.")
    if not settings.termii_base_url:
        logger.warning(
            "TERMII_BASE_URL is empty — Termii sends will fail. It is "
            "per-account (e.g. https://api.termii.com); copy yours from the "
            "Termii dashboard."
        )
    if not settings.termii_device_id:
        logger.warning(
            "TERMII_DEVICE_ID is empty — Termii free-form WhatsApp sends "
            "will fail. Find the WhatsApp device id on the Termii dashboard."
        )
    if not settings.jwt_secret:
        logger.warning(
            "JWT_SECRET is empty — create_handoff_link cannot sign handoff "
            "tokens. Set JWT_SECRET (e.g. `openssl rand -hex 32`)."
        )
    if not settings.openrouter_api_key:
        logger.warning(
            "OPENROUTER_API_KEY is empty — the ADK agent cannot call the LLM. "
            "Set OPENROUTER_API_KEY to enable agent replies."
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build a singleton :class:`Settings` from the environment.

    Only ``TERMII_API_KEY`` is required at import time; the rest are checked
    lazily by the feature that needs them (and warned about at startup).
    """
    return Settings(
        termii_api_key=_required("TERMII_API_KEY"),
        termii_base_url=_env("TERMII_BASE_URL", "") or "",
        termii_device_id=_env("TERMII_DEVICE_ID", "") or "",
        termii_send_timeout_seconds=float(_env("TERMII_SEND_TIMEOUT_SECONDS", "15") or "15"),
        webhook_bearer_token=_env("WEBHOOK_BEARER_TOKEN", "") or "",
        webhook_path_secret=_env("WEBHOOK_PATH_SECRET", "") or "",
        openrouter_api_key=_env("OPENROUTER_API_KEY", "") or "",
        openrouter_base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") or "https://openrouter.ai/api/v1",
        # B5: default model is now google/gemini-2.5-flash.
        openrouter_model=_env("OPENROUTER_MODEL", "google/gemini-2.5-flash") or "google/gemini-2.5-flash",
        openrouter_site_url=_env("OPENROUTER_SITE_URL", "https://example.com") or "https://example.com",
        openrouter_app_name=_env("OPENROUTER_APP_NAME", "whatsapp-adk-service") or "whatsapp-adk-service",
        cors_origins=_env("CORS_ORIGINS", "*") or "*",
        adk_app_name=_env("ADK_APP_NAME", "whatsapp_assistant") or "whatsapp_assistant",
        agent_max_iters=int(_env("AGENT_MAX_ITERS", "6") or "6"),
        jwt_secret=_env("JWT_SECRET", "") or "",
        jwt_algorithm=_env("JWT_ALGORITHM", "HS256") or "HS256",
        # D4: default TTL is now 3600s (1 hour).
        jwt_ttl_seconds=int(_env("JWT_TTL_SECONDS", "3600") or "3600"),
        handoff_base_url=_env("HANDOFF_BASE_URL", "https://app.example.com/handoff") or "https://app.example.com/handoff",
        handoff_token_param=_env("HANDOFF_TOKEN_PARAM", "t") or "t",
        whatsapp_business_number=_env("WHATSAPP_BUSINESS_NUMBER", "") or "",
        dedupe_ttl_seconds=int(_env("DEDUPE_TTL_SECONDS", "86400") or "86400"),
        log_level=_env("LOG_LEVEL", "INFO") or "INFO",
        max_history_messages=int(_env("MAX_HISTORY_MESSAGES", "50") or "50"),
    )


def reset_settings_cache() -> None:
    """Test helper: drop the cached :class:`Settings` so env changes apply."""
    get_settings.cache_clear()
