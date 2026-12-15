"""In-memory store for per-phone sessions.

Responsibilities:

* **Dedup** inbound Termii messages by ``message_id`` so a re-delivered
  webhook never triggers a second agent turn.
* **Per-phone session state** keyed by normalised phone number, holding the
  ADK session id, conversation history, arbitrary state dict, and the list
  of handoff tokens minted for that session.
* **Token → phone/session index** so ``/api/context`` can resolve a token
  to its session in O(1).

This is intentionally process-local. Swapping in Redis/Postgres later means
implementing the same interface.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def normalise_phone(phone: str) -> str:
    """Normalise a phone number to a stable key.

    Strips whitespace, leading ``+``, and a leading ``00`` international
    prefix. Termii delivers numbers in international format already, so this
    is mostly defensive.
    """
    if phone is None:
        return ""
    p = str(phone).strip()
    if p.startswith("+"):
        p = p[1:]
    elif p.startswith("00"):
        p = p[2:]
    # keep only digits to avoid ``234 806 ...`` vs ``234806...`` mismatches
    digits = "".join(ch for ch in p if ch.isdigit())
    return digits


@dataclass
class TurnRecord:
    """One round of conversation: user message in, agent reply out."""

    role: str  # "user" | "assistant" | "tool"
    content: str
    timestamp: float
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "tool_result": self.tool_result,
            "meta": self.meta,
        }


@dataclass
class Session:
    phone: str
    session_id: str
    created_at: float
    updated_at: float
    history: List[TurnRecord] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)
    handoff_tokens: List[str] = field(default_factory=list)
    # ADK session reference (set lazily by the agent module).
    adk_session: Any = None

    def to_dict(self, *, include_adk: bool = False) -> Dict[str, Any]:
        data = {
            "phone": self.phone,
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "history": [t.to_dict() for t in self.history],
            "state": dict(self.state),
            "handoff_tokens": list(self.handoff_tokens),
        }
        if include_adk:
            data["adk_session_id"] = getattr(self.adk_session, "id", None)
        return data


class SessionStore:
    """Thread-safe in-memory store.

    A single :class:`SessionStore` instance is shared by the FastAPI app.
    All mutations go through the internal lock.
    """

    def __init__(self, *, max_history_messages: int = 50) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, Session] = {}
        self._seen_message_ids: Dict[str, float] = {}
        # token -> (phone, session_id, issued_at, claims)
        self._tokens: Dict[str, Tuple[str, str, float, Dict[str, Any]]] = {}
        self._max_history = max_history_messages

    # ---- dedupe ---------------------------------------------------------

    def is_duplicate(self, message_id: str) -> bool:
        """Return True if ``message_id`` was already seen.

        Also acts as the record: a second call with the same id returns True.
        """
        if not message_id:
            return False
        with self._lock:
            if message_id in self._seen_message_ids:
                return True
            self._seen_message_ids[message_id] = time.time()
            return False

    def saw_message(self, message_id: str) -> None:
        """Explicitly mark ``message_id`` as seen without checking."""
        if message_id:
            with self._lock:
                self._seen_message_ids[message_id] = time.time()

    # ---- sessions -------------------------------------------------------

    def get_or_create_session(self, phone: str) -> Session:
        key = normalise_phone(phone)
        if not key:
            raise ValueError("Cannot create session for empty phone number")
        with self._lock:
            sess = self._sessions.get(key)
            if sess is None:
                now = time.time()
                sess = Session(
                    phone=key,
                    session_id=f"sess_{uuid.uuid4().hex[:16]}",
                    created_at=now,
                    updated_at=now,
                )
                self._sessions[key] = sess
            return sess

    def get_session(self, phone: str) -> Optional[Session]:
        key = normalise_phone(phone)
        if not key:
            return None
        with self._lock:
            return self._sessions.get(key)

    def get_session_by_id(self, session_id: str) -> Optional[Session]:
        with self._lock:
            for sess in self._sessions.values():
                if sess.session_id == session_id:
                    return sess
        return None

    def touch(self, session: Session) -> None:
        with self._lock:
            session.updated_at = time.time()

    # ---- history --------------------------------------------------------

    def append_history(self, session: Session, turn: TurnRecord) -> None:
        with self._lock:
            session.history.append(turn)
            if len(session.history) > self._max_history:
                # drop oldest, keep most recent
                overflow = len(session.history) - self._max_history
                del session.history[:overflow]
            session.updated_at = time.time()

    def update_state(self, session: Session, updates: Dict[str, Any]) -> None:
        with self._lock:
            session.state.update(updates)
            session.updated_at = time.time()

    # ---- tokens ---------------------------------------------------------

    def register_token(
        self,
        token: str,
        phone: str,
        session_id: str,
        claims: Dict[str, Any],
    ) -> None:
        with self._lock:
            self._tokens[token] = (normalise_phone(phone), session_id, time.time(), dict(claims))
            sess = self._sessions.get(normalise_phone(phone))
            if sess is not None and token not in sess.handoff_tokens:
                sess.handoff_tokens.append(token)

    def resolve_token(self, token: str) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """Return ``(phone, session_id, claims)`` or ``None`` if unknown."""
        with self._lock:
            entry = self._tokens.get(token)
            if entry is None:
                return None
            phone, session_id, _issued_at, claims = entry
            return phone, session_id, dict(claims)

    # ---- introspection (admin/tests) -----------------------------------

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "seen_message_ids": len(self._seen_message_ids),
                "tokens": len(self._tokens),
            }

    def reset(self) -> None:
        """Test helper: wipe everything."""
        with self._lock:
            self._sessions.clear()
            self._seen_message_ids.clear()
            self._tokens.clear()
