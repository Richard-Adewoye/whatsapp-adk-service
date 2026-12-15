"""Application configuration loaded from environment variables.

All secrets and deployment-specific values live here so the rest of the
package never touches ``os.environ`` directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional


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
    termii_base_url: str = "https://api.termii.com"
    termii_sender_id: str = "NORK"  # WhatsApp sender ID / device name (3-11 chars)
    termii_channel: str = "whatsapp"  # whatsapp | dnd | generic
    termii_message_type: str = "plain"  # plain | unicode
    termii_send_timeout_seconds: float = 15.0

    # --- Webhook auth -----------------------------------------------------
    # Bearer token that Termii (or your proxy) must send in the
    # Authorization header to POST /webhook/termii. Empty disables the check.
    webhook_bearer_token: str = ""

    # --- OpenRouter / LiteLLM --------------------------------------------
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o"
    openrouter_site_url: str = "https://example.com"
    openrouter_app_name: str = "whatsapp-adk-service"

    # --- Agent / sessions -------------------------------------------------
    adk_app_name: str = "whatsapp_support"
    agent_max_iters: int = 6  # safety cap on ADK agent loops

    # --- JWT handoff link -------------------------------------------------
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_ttl_seconds: int = 900  # 15 minutes
    handoff_base_url: str = "https://app.example.com/handoff"
    # Query param name appended to handoff_base_url that carries the token.
    handoff_token_param: str = "t"

    # --- Misc -------------------------------------------------------------
    log_level: str = "INFO"
    max_history_messages: int = 50  # cap stored per phone session

    @property
    def webhook_auth_enabled(self) -> bool:
        return bool(self.webhook_bearer_token)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build a singleton :class:`Settings` from the environment.

    Some fields are required at startup (Termii API key); others are required
    lazily by the feature that needs them (JWT secret is checked when a
    handoff link is created, OpenRouter key when the agent runs).
    """
    return Settings(
        termii_api_key=_required("TERMII_API_KEY"),
        termii_base_url=_env("TERMII_BASE_URL", "https://api.termii.com") or "https://api.termii.com",
        termii_sender_id=_env("TERMII_SENDER_ID", "NORK") or "NORK",
        termii_channel=_env("TERMII_CHANNEL", "whatsapp") or "whatsapp",
        termii_message_type=_env("TERMII_MESSAGE_TYPE", "plain") or "plain",
        termii_send_timeout_seconds=float(_env("TERMII_SEND_TIMEOUT_SECONDS", "15") or "15"),
        webhook_bearer_token=_env("WEBHOOK_BEARER_TOKEN", "") or "",
        openrouter_api_key=_env("OPENROUTER_API_KEY", "") or "",
        openrouter_base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") or "https://openrouter.ai/api/v1",
        openrouter_model=_env("OPENROUTER_MODEL", "openai/gpt-4o") or "openai/gpt-4o",
        openrouter_site_url=_env("OPENROUTER_SITE_URL", "https://example.com") or "https://example.com",
        openrouter_app_name=_env("OPENROUTER_APP_NAME", "whatsapp-adk-service") or "whatsapp-adk-service",
        adk_app_name=_env("ADK_APP_NAME", "whatsapp_support") or "whatsapp_support",
        agent_max_iters=int(_env("AGENT_MAX_ITERS", "6") or "6"),
        jwt_secret=_env("JWT_SECRET", "") or "",
        jwt_algorithm=_env("JWT_ALGORITHM", "HS256") or "HS256",
        jwt_ttl_seconds=int(_env("JWT_TTL_SECONDS", "900") or "900"),
        handoff_base_url=_env("HANDOFF_BASE_URL", "https://app.example.com/handoff") or "https://app.example.com/handoff",
        handoff_token_param=_env("HANDOFF_TOKEN_PARAM", "t") or "t",
        log_level=_env("LOG_LEVEL", "INFO") or "INFO",
        max_history_messages=int(_env("MAX_HISTORY_MESSAGES", "50") or "50"),
    )


def reset_settings_cache() -> None:
    """Test helper: drop the cached :class:`Settings` so env changes apply."""
    get_settings.cache_clear()
