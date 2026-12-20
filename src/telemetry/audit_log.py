from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.gate.models import ApprovalChannel

DEFAULT_AUDIT_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "audit.jsonl"


class AuditLogger:
    """Append-only JSONL audit logger for approval attempts and decisions."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_AUDIT_LOG_PATH
        self._lock = threading.Lock()

    def log_decision(
        self,
        *,
        request_id: str,
        action_name: str,
        channel: ApprovalChannel | str,
        approved: bool,
        reason: str,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        """Append a single decision record without storing codes or hashes."""
        event_time = timestamp if timestamp is not None else datetime.now(timezone.utc)
        if event_time.tzinfo is None or event_time.utcoffset() is None:
            raise ValueError("Audit timestamp must be timezone-aware.")
        event_time_utc = event_time.astimezone(timezone.utc)

        channel_value = channel.value if isinstance(channel, ApprovalChannel) else str(channel)

        entry: dict[str, Any] = {
            "timestamp": event_time_utc.isoformat(),
            "request_id": request_id,
            "action_name": action_name,
            "channel": channel_value,
            "approved": bool(approved),
            "reason": reason,
        }

        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{line}\n")

        return entry
