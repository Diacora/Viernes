from __future__ import annotations

import contextlib
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MEMORY_DB_PATH = PROJECT_ROOT / "data" / "viernes_memory.db"

ALLOWED_RECURRENCES = frozenset({"yearly"})
VALID_REMINDER_STATUSES = frozenset({"pending", "done"})


class _Unset:
    """Sentinel distinguishing an omitted parameter from an explicit None."""

    __slots__ = ()


_UNSET = _Unset()

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_SENSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bgh[pousr]_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bya29\.[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[0-9A-Za-z\-_\.=]{16,}\b"),
    re.compile(
        r"(?i)\b(?:password|passwd|contrase[ñn]a|oauth[_\s-]*token|access[_\s-]*token|"
        r"refresh[_\s-]*token|api[_\s-]*key|client[_\s-]*secret)\s*[:=]\s*\S+"
    ),
    re.compile(
        r"(?i)\b(?:otp|c[óo]digo\s+(?:otp|de\s+aprobaci[óo]n|temporal))\s*(?:[:=]|es\b)\s*\d{4,8}\b"
    ),
)


def _reject_sensitive_content(text: str) -> None:
    """Reject obvious passwords, OAuth/API tokens, or OTP codes before persisting."""
    for pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
            raise ValueError(
                "Refused to store sensitive secret, token, password, or OTP code in SQLite memory."
            )


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_timestamp(
    value: datetime | str,
    *,
    local_tz: tzinfo | None = None,
) -> datetime:
    """Parse a datetime or ISO string to timezone-aware UTC.

    Date-only strings (`YYYY-MM-DD`) are interpreted as 00:00:00 in `local_tz`
    (defaults to the host OS local timezone) and then converted to UTC.
    Datetime strings including a time component MUST include an explicit UTC
    offset or trailing `Z`.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime values must be timezone-aware.")
        return value.astimezone(timezone.utc)

    if not isinstance(value, str):
        raise ValueError("Timestamp must be a timezone-aware datetime or ISO-8601 string.")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Timestamp string must not be empty.")

    if _DATE_ONLY_RE.fullmatch(cleaned):
        year, month, day = (int(part) for part in cleaned.split("-"))
        effective_tz = local_tz if local_tz is not None else datetime.now().astimezone().tzinfo
        local_midnight = datetime(year, month, day, 0, 0, 0, tzinfo=effective_tz)
        return local_midnight.astimezone(timezone.utc)

    iso_candidate = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(
            f"Invalid ISO-8601 timestamp '{cleaned}'. Use YYYY-MM-DD or full ISO-8601 with timezone."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"Timestamp '{cleaned}' is missing a timezone offset (use 'Z' or e.g. '-06:00')."
        )
    return parsed.astimezone(timezone.utc)


def _add_one_year_utc(due_at_utc_str: str) -> str:
    """Advance a canonical UTC timestamp by 1 year (clamping Feb 29 to Feb 28 on non-leap years)."""
    dt = _parse_utc_timestamp(due_at_utc_str)
    next_year = dt.year + 1
    try:
        advanced = dt.replace(year=next_year)
    except ValueError:
        advanced = dt.replace(year=next_year, day=28)
    return _format_utc(advanced)


def _row_to_memory(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "category": str(row["category"]),
        "content": str(row["content"]),
        "created_at_utc": str(row["created_at_utc"]),
        "updated_at_utc": str(row["updated_at_utc"]),
    }


def _row_to_reminder(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "due_at_utc": str(row["due_at_utc"]),
        "recurrence": row["recurrence"],
        "status": str(row["status"]),
        "created_at_utc": str(row["created_at_utc"]),
    }


class MemoryStore:
    """Local-first persistent memory and reminder store backed by stdlib sqlite3."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        local_tz: tzinfo | None = None,
    ) -> None:
        self._is_memory_db = isinstance(db_path, str) and db_path == ":memory:"
        self.db_path: Path | str = (
            ":memory:"
            if self._is_memory_db
            else (Path(db_path).resolve() if db_path is not None else DEFAULT_MEMORY_DB_PATH)
        )
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))
        self._local_tz = local_tz
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None

        if self._is_memory_db:
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row
        else:
            assert isinstance(self.db_path, Path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_schema()

    def _now_utc(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("MemoryStore clock must return a timezone-aware datetime.")
        return now.astimezone(timezone.utc)

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory_db:
            assert self._memory_conn is not None
            yield self._memory_conn
            return

        assert isinstance(self.db_path, Path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connection() as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        category TEXT NOT NULL DEFAULT 'general',
                        content TEXT NOT NULL,
                        created_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reminders (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        title TEXT NOT NULL,
                        due_at_utc TEXT NOT NULL,
                        recurrence TEXT,
                        status TEXT NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'done')),
                        created_at_utc TEXT NOT NULL
                    )
                    """
                )

    def close(self) -> None:
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def remember(self, content: str, category: str = "general") -> dict[str, Any]:
        """Store a user fact/memory after verifying it does not contain secrets or OTPs."""
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Memory content must not be empty.")
        _reject_sensitive_content(cleaned_content)

        cleaned_category = category.strip() if category else "general"
        if not cleaned_category:
            cleaned_category = "general"

        now_str = _format_utc(self._now_utc())
        with self._lock, self._connection() as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO memories (category, content, created_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cleaned_category, cleaned_content, now_str, now_str),
                )
                memory_id = int(cursor.lastrowid)
                row = conn.execute(
                    "SELECT id, category, content, created_at_utc, updated_at_utc "
                    "FROM memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
        assert row is not None
        return _row_to_memory(row)

    def recall(self, query: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve memories matching query (content/category) or most recent memories."""
        if limit <= 0:
            raise ValueError("limit must be positive.")

        cleaned_query = query.strip() if isinstance(query, str) else ""
        with self._lock, self._connection() as conn:
            if cleaned_query:
                escaped = (
                    cleaned_query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                )
                like_pattern = f"%{escaped}%"
                rows = conn.execute(
                    """
                    SELECT id, category, content, created_at_utc, updated_at_utc
                    FROM memories
                    WHERE lower(content) LIKE lower(?) ESCAPE '\\'
                       OR lower(category) LIKE lower(?) ESCAPE '\\'
                    ORDER BY updated_at_utc DESC, id DESC
                    LIMIT ?
                    """,
                    (like_pattern, like_pattern, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, category, content, created_at_utc, updated_at_utc
                    FROM memories
                    ORDER BY updated_at_utc DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [_row_to_memory(row) for row in rows]

    def forget(self, memory_id: int) -> bool:
        """Delete a stored memory by ID. Returns True if a row was removed."""
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            raise ValueError("memory_id must be a positive integer.")

        with self._lock, self._connection() as conn:
            with conn:
                cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                return cursor.rowcount > 0

    def add_reminder(
        self,
        title: str,
        due_at_utc: datetime | str,
        recurrence: str | None = None,
        *,
        tz: tzinfo | None = None,
    ) -> dict[str, Any]:
        """Create a pending reminder.

        - `recurrence` accepts only `None` or `"yearly"` in Sprint 4.
        - Date-only `YYYY-MM-DD` strings are interpreted as 00:00:00 in local timezone
          (`tz`, `self._local_tz`, or the host OS timezone) and converted to UTC.
        """
        cleaned_title = title.strip()
        if not cleaned_title:
            raise ValueError("Reminder title must not be empty.")
        _reject_sensitive_content(cleaned_title)

        normalized_recurrence: str | None = None
        if recurrence is not None:
            candidate = recurrence.strip().lower()
            if candidate:
                if candidate not in ALLOWED_RECURRENCES:
                    allowed_str = ", ".join(sorted(ALLOWED_RECURRENCES))
                    raise ValueError(
                        f"Unsupported recurrence '{recurrence}'. Allowed values: {allowed_str} or None."
                    )
                normalized_recurrence = candidate

        effective_tz = tz if tz is not None else self._local_tz
        due_dt_utc = _parse_utc_timestamp(due_at_utc, local_tz=effective_tz)
        due_str = _format_utc(due_dt_utc)
        now_str = _format_utc(self._now_utc())

        with self._lock, self._connection() as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO reminders (title, due_at_utc, recurrence, status, created_at_utc)
                    VALUES (?, ?, ?, 'pending', ?)
                    """,
                    (cleaned_title, due_str, normalized_recurrence, now_str),
                )
                reminder_id = int(cursor.lastrowid)
                row = conn.execute(
                    "SELECT id, title, due_at_utc, recurrence, status, created_at_utc "
                    "FROM reminders WHERE id = ?",
                    (reminder_id,),
                ).fetchone()
        assert row is not None
        return _row_to_reminder(row)

    def get_reminder(self, reminder_id: int) -> dict[str, Any] | None:
        if isinstance(reminder_id, bool) or not isinstance(reminder_id, int) or reminder_id <= 0:
            raise ValueError("reminder_id must be a positive integer.")

        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT id, title, due_at_utc, recurrence, status, created_at_utc "
                "FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
        return _row_to_reminder(row) if row is not None else None

    def list_reminders(
        self,
        *,
        status: str | None = "pending",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List reminders filtered optionally by status ('pending', 'done', or None for all)."""
        if limit <= 0:
            raise ValueError("limit must be positive.")
        if status is not None and status not in VALID_REMINDER_STATUSES:
            raise ValueError("status must be 'pending', 'done', or None.")

        with self._lock, self._connection() as conn:
            if status is None:
                rows = conn.execute(
                    """
                    SELECT id, title, due_at_utc, recurrence, status, created_at_utc
                    FROM reminders
                    ORDER BY due_at_utc ASC, id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, title, due_at_utc, recurrence, status, created_at_utc
                    FROM reminders
                    WHERE status = ?
                    ORDER BY due_at_utc ASC, id ASC
                    LIMIT ?
                    """,
                    (status, limit),
                ).fetchall()
        return [_row_to_reminder(row) for row in rows]

    def list_due_reminders(self, now_utc: datetime | str | None = None) -> list[dict[str, Any]]:
        """Return all pending reminders whose due_at_utc <= now_utc."""
        cutoff_dt = (
            _parse_utc_timestamp(now_utc, local_tz=self._local_tz)
            if now_utc is not None
            else self._now_utc()
        )
        cutoff_str = _format_utc(cutoff_dt)

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, due_at_utc, recurrence, status, created_at_utc
                FROM reminders
                WHERE status = 'pending' AND due_at_utc <= ?
                ORDER BY due_at_utc ASC, id ASC
                """,
                (cutoff_str,),
            ).fetchall()
        return [_row_to_reminder(row) for row in rows]

    def list_upcoming_reminders(
        self,
        now_utc: datetime | str | None = None,
        *,
        hours: int = 72,
    ) -> list[dict[str, Any]]:
        """Return pending reminders strictly in the future within (now_utc, now_utc + hours]."""
        if isinstance(hours, bool) or not isinstance(hours, int) or hours <= 0:
            raise ValueError("hours must be a positive integer.")

        start_dt = (
            _parse_utc_timestamp(now_utc, local_tz=self._local_tz)
            if now_utc is not None
            else self._now_utc()
        )
        end_dt = start_dt + timedelta(hours=hours)
        start_str = _format_utc(start_dt)
        end_str = _format_utc(end_dt)

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, due_at_utc, recurrence, status, created_at_utc
                FROM reminders
                WHERE status = 'pending' AND due_at_utc > ? AND due_at_utc <= ?
                ORDER BY due_at_utc ASC, id ASC
                """,
                (start_str, end_str),
            ).fetchall()
        return [_row_to_reminder(row) for row in rows]

    def list_due_or_today_reminders(
        self,
        now: datetime | str | None = None,
        *,
        tz: tzinfo | None = None,
    ) -> list[dict[str, Any]]:
        """Return all pending reminders due now or before the end of today in local time.

        End of today (23:59:59) is computed in the target local timezone (`tz`,
        `self._local_tz`, an explicitly offset-aware `now`, or the host OS local
        timezone) and converted to UTC before querying SQLite.
        """
        effective_tz = tz if tz is not None else self._local_tz

        if now is None:
            now_dt = self._now_utc()
            now_local = (
                now_dt.astimezone(effective_tz)
                if effective_tz is not None
                else now_dt.astimezone()
            )
        elif isinstance(now, datetime):
            if now.tzinfo is None or now.utcoffset() is None:
                raise ValueError("now must be timezone-aware.")
            if effective_tz is not None:
                now_local = now.astimezone(effective_tz)
            elif now.tzinfo == timezone.utc:
                now_local = now.astimezone()
            else:
                now_local = now
        else:
            parsed_utc = _parse_utc_timestamp(now, local_tz=effective_tz)
            now_local = (
                parsed_utc.astimezone(effective_tz)
                if effective_tz is not None
                else parsed_utc.astimezone()
            )

        end_of_local_day = datetime(
            now_local.year,
            now_local.month,
            now_local.day,
            23,
            59,
            59,
            tzinfo=now_local.tzinfo,
        )
        end_of_day_utc_str = _format_utc(end_of_local_day.astimezone(timezone.utc))

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, title, due_at_utc, recurrence, status, created_at_utc
                FROM reminders
                WHERE status = 'pending' AND due_at_utc <= ?
                ORDER BY due_at_utc ASC, id ASC
                """,
                (end_of_day_utc_str,),
            ).fetchall()
        return [_row_to_reminder(row) for row in rows]

    def mark_reminder_done(self, reminder_id: int) -> bool:
        """Atomically mark a pending reminder as done and reschedule yearly recurrences.

        Both the UPDATE to 'done' (guarded by `status = 'pending'`) and the INSERT
        of next year's pending occurrence run in a single SQLite transaction,
        guaranteeing idempotency.
        """
        if isinstance(reminder_id, bool) or not isinstance(reminder_id, int) or reminder_id <= 0:
            raise ValueError("reminder_id must be a positive integer.")

        now_str = _format_utc(self._now_utc())
        with self._lock, self._connection() as conn:
            previous_isolation = conn.isolation_level
            conn.isolation_level = None
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT id, title, due_at_utc, recurrence, status "
                        "FROM reminders WHERE id = ?",
                        (reminder_id,),
                    ).fetchone()
                    if row is None or row["status"] != "pending":
                        conn.execute("ROLLBACK")
                        return False

                    cursor = conn.execute(
                        "UPDATE reminders SET status = 'done' "
                        "WHERE id = ? AND status = 'pending'",
                        (reminder_id,),
                    )
                    if cursor.rowcount != 1:
                        conn.execute("ROLLBACK")
                        return False

                    if row["recurrence"] == "yearly":
                        next_due_str = _add_one_year_utc(str(row["due_at_utc"]))
                        conn.execute(
                            """
                            INSERT INTO reminders (title, due_at_utc, recurrence, status, created_at_utc)
                            VALUES (?, ?, 'yearly', 'pending', ?)
                            """,
                            (str(row["title"]), next_due_str, now_str),
                        )

                    conn.execute("COMMIT")
                    return True
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.isolation_level = previous_isolation

    def update_reminder(
        self,
        reminder_id: int,
        title: str | None = None,
        due_at_utc: datetime | str | None = None,
        recurrence: str | None | _Unset = _UNSET,
        *,
        tz: tzinfo | None = None,
    ) -> dict[str, Any] | None:
        """Update title, due_at_utc, and/or recurrence of a pending reminder.

        Uses `_UNSET` to distinguish omitting `recurrence` (keep current value)
        from passing `None` (clear recurrence). Returns `None` if the reminder
        does not exist or is already `done`.
        """
        if isinstance(reminder_id, bool) or not isinstance(reminder_id, int) or reminder_id <= 0:
            raise ValueError("reminder_id must be a positive integer.")

        if title is None and due_at_utc is None and isinstance(recurrence, _Unset):
            raise ValueError(
                "At least one field (title, due_at_utc, or recurrence) must be provided."
            )

        new_title: str | None = None
        if title is not None:
            cleaned_title = title.strip()
            if not cleaned_title:
                raise ValueError("Reminder title must not be empty.")
            _reject_sensitive_content(cleaned_title)
            new_title = cleaned_title

        new_due_str: str | None = None
        if due_at_utc is not None:
            effective_tz = tz if tz is not None else self._local_tz
            due_dt_utc = _parse_utc_timestamp(due_at_utc, local_tz=effective_tz)
            new_due_str = _format_utc(due_dt_utc)

        update_recurrence = not isinstance(recurrence, _Unset)
        new_recurrence: str | None = None
        if update_recurrence and recurrence is not None:
            candidate = recurrence.strip().lower()
            if candidate:
                if candidate not in ALLOWED_RECURRENCES:
                    allowed_str = ", ".join(sorted(ALLOWED_RECURRENCES))
                    raise ValueError(
                        f"Unsupported recurrence '{recurrence}'. "
                        f"Allowed values: {allowed_str} or None."
                    )
                new_recurrence = candidate

        with self._lock, self._connection() as conn:
            previous_isolation = conn.isolation_level
            conn.isolation_level = None
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT id, title, due_at_utc, recurrence, status "
                        "FROM reminders WHERE id = ?",
                        (reminder_id,),
                    ).fetchone()
                    if row is None or row["status"] != "pending":
                        conn.execute("ROLLBACK")
                        return None

                    final_title = new_title if new_title is not None else str(row["title"])
                    final_due = new_due_str if new_due_str is not None else str(row["due_at_utc"])
                    final_recurrence = new_recurrence if update_recurrence else row["recurrence"]

                    cursor = conn.execute(
                        """
                        UPDATE reminders
                        SET title = ?, due_at_utc = ?, recurrence = ?
                        WHERE id = ? AND status = 'pending'
                        """,
                        (final_title, final_due, final_recurrence, reminder_id),
                    )
                    if cursor.rowcount != 1:
                        conn.execute("ROLLBACK")
                        return None

                    updated_row = conn.execute(
                        "SELECT id, title, due_at_utc, recurrence, status, created_at_utc "
                        "FROM reminders WHERE id = ?",
                        (reminder_id,),
                    ).fetchone()
                    conn.execute("COMMIT")
                    return _row_to_reminder(updated_row) if updated_row is not None else None
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.isolation_level = previous_isolation

    def delete_reminder(self, reminder_id: int) -> bool:
        """Physically delete a reminder without triggering yearly rescheduling."""
        if isinstance(reminder_id, bool) or not isinstance(reminder_id, int) or reminder_id <= 0:
            raise ValueError("reminder_id must be a positive integer.")

        with self._lock, self._connection() as conn:
            with conn:
                cursor = conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
                return cursor.rowcount > 0
