from __future__ import annotations

import base64
import re
from collections.abc import Callable, Sequence
from datetime import datetime, timezone, tzinfo
from email.message import EmailMessage
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from src.adapters.openjarvis_runner import ToolCall

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CREDENTIALS_PATH = PROJECT_ROOT / "secrets" / "credentials.json"
DEFAULT_TOKEN_PATH = PROJECT_ROOT / "secrets" / "token.json"

READ_ONLY_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/calendar.readonly",
)
READ_WRITE_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.events",
)

WORKSPACE_READ_TOOLS = frozenset({"gmail_search", "gmail_read", "calendar_list_events"})
WORKSPACE_DRAFT_TOOLS = frozenset({"gmail_draft"})
WORKSPACE_WRITE_TOOLS = frozenset({"gmail_send", "gmail_delete", "calendar_write"})
WORKSPACE_SUPPORTED_TOOLS = WORKSPACE_READ_TOOLS | WORKSPACE_DRAFT_TOOLS | WORKSPACE_WRITE_TOOLS

DEFAULT_MAX_BODY_CHARS = 6000
DEFAULT_MAX_DESCRIPTION_CHARS = 1000
MAX_GMAIL_SEARCH_RESULTS = 25
MAX_CALENDAR_LIST_RESULTS = 50

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FORBIDDEN_HEADER_CHARS = ("\r", "\n", "\x00")


class WorkspaceError(RuntimeError):
    """Structured error raised for Google Workspace OAuth or API failures."""


def get_workspace_scopes(read_only: bool) -> tuple[str, ...]:
    """Return minimal OAuth 2.0 scopes for read-only or read/write Workspace mode."""
    return READ_ONLY_SCOPES if read_only else READ_WRITE_SCOPES


class _HTMLTextExtractor(HTMLParser):
    """Strip HTML tags, scripts, and styles using stdlib html.parser."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in {"p", "br", "div", "li", "tr"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _strip_html(html_text: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(html_text)
    parser.close()
    return parser.get_text()


def _decode_base64url(data: str) -> str:
    cleaned = data.strip()
    if not cleaned:
        return ""
    padded = cleaned + "=" * (-len(cleaned) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _collect_mime_bodies(
    payload: dict[str, Any],
    plain_parts: list[str],
    html_parts: list[str],
) -> None:
    """Recursively traverse Gmail payload and nested parts for text/plain and text/html."""
    mime_type = str(payload.get("mimeType", "")).lower()
    body_obj = payload.get("body")
    body_data = body_obj.get("data") if isinstance(body_obj, dict) else None

    if isinstance(body_data, str) and body_data.strip():
        if mime_type == "text/plain":
            plain_parts.append(_decode_base64url(body_data))
        elif mime_type == "text/html":
            html_parts.append(_decode_base64url(body_data))
        elif not payload.get("parts") and not mime_type:
            plain_parts.append(_decode_base64url(body_data))

    parts = payload.get("parts")
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict):
                _collect_mime_bodies(part, plain_parts, html_parts)


def extract_email_body(payload: dict[str, Any], max_chars: int = DEFAULT_MAX_BODY_CHARS) -> tuple[str, bool]:
    """Extract preferred text/plain (fallback stripped text/html) and truncate safely."""
    plain_parts: list[str] = []
    html_parts: list[str] = []
    _collect_mime_bodies(payload, plain_parts, html_parts)

    if plain_parts:
        text = "\n\n".join(chunk.strip() for chunk in plain_parts if chunk.strip())
    elif html_parts:
        joined_html = "\n".join(html_parts)
        text = _strip_html(joined_html)
    else:
        text = ""

    if len(text) > max_chars:
        return f"{text[:max_chars]}\n...[truncated]", True
    return text, False


def _extract_headers(payload: dict[str, Any]) -> dict[str, str]:
    headers = payload.get("headers")
    result: dict[str, str] = {}
    if isinstance(headers, list):
        for item in headers:
            if isinstance(item, dict):
                name = str(item.get("name", "")).strip().lower()
                value = str(item.get("value", "")).strip()
                if name:
                    result[name] = value
    return result


def _validate_no_header_injection(value: str, field_name: str) -> str:
    if any(ch in value for ch in _FORBIDDEN_HEADER_CHARS):
        raise ValueError(
            f"Invalid {field_name}: CR/LF/NUL characters are forbidden (header injection blocked)."
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def _validate_email_address(raw_value: str, field_name: str = "to") -> str:
    cleaned = _validate_no_header_injection(raw_value, field_name)
    _, addr = parseaddr(cleaned)
    if not addr or "@" not in addr:
        raise ValueError(f"Invalid email address in '{field_name}': {cleaned}")
    local_part, _, domain = addr.partition("@")
    if not local_part or "." not in domain or domain.startswith(".") or domain.endswith("."):
        raise ValueError(f"Invalid email address in '{field_name}': {cleaned}")
    return cleaned


def _parse_rfc3339_datetime(
    raw_value: str,
    *,
    local_tz: tzinfo,
    date_only_end_of_day: bool = False,
    allow_date_only: bool = True,
) -> datetime:
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("Timestamp must not be empty.")

    if _DATE_ONLY_RE.fullmatch(cleaned):
        if not allow_date_only:
            raise ValueError(
                f"Timestamp '{cleaned}' must include an explicit time and timezone offset (RFC3339)."
            )
        year, month, day = (int(p) for p in cleaned.split("-"))
        if date_only_end_of_day:
            return datetime(year, month, day, 23, 59, 59, tzinfo=local_tz)
        return datetime(year, month, day, 0, 0, 0, tzinfo=local_tz)

    iso_candidate = f"{cleaned[:-1]}+00:00" if cleaned.endswith(("Z", "z")) else cleaned
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid RFC3339/ISO-8601 timestamp: '{cleaned}'.") from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"Timestamp '{cleaned}' must be timezone-aware (include 'Z' or offset like '-06:00')."
        )
    return parsed


def _format_local_datetime_if_possible(raw_value: str | None, local_tz: tzinfo) -> str | None:
    if not raw_value:
        return None
    if _DATE_ONLY_RE.fullmatch(raw_value.strip()):
        return raw_value.strip()
    try:
        dt = _parse_rfc3339_datetime(raw_value, local_tz=local_tz, allow_date_only=False)
    except ValueError:
        return raw_value
    return dt.astimezone(local_tz).isoformat(timespec="seconds")


def _has_required_scopes(creds: Any, required_scopes: Sequence[str]) -> bool:
    has_scopes_fn = getattr(creds, "has_scopes", None)
    if callable(has_scopes_fn):
        return bool(has_scopes_fn(list(required_scopes)))
    granted = getattr(creds, "scopes", None)
    if granted is None:
        return True
    return set(required_scopes).issubset(set(granted))


def _default_credentials_loader(token_path: Path, scopes: Sequence[str]) -> Any:
    from google.oauth2.credentials import Credentials

    return Credentials.from_authorized_user_file(str(token_path), list(scopes))


def _default_token_refresher(creds: Any) -> None:
    from google.auth.transport.requests import Request

    creds.refresh(Request())


def _default_oauth_flow_runner(credentials_path: Path, scopes: Sequence[str]) -> Any:
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), list(scopes))
    return flow.run_local_server(port=0, access_type="offline", prompt="consent")


def _default_token_writer(token_path: Path, creds: Any) -> None:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")


def _default_service_builder(service_name: str, version: str, creds: Any) -> Any:
    from googleapiclient.discovery import build

    return build(service_name, version, credentials=creds, cache_discovery=False)


def _wrap_workspace_exception(exc: Exception, action: str) -> WorkspaceError:
    """Convert Google HttpError, RefreshError, or OAuth cancellation into WorkspaceError."""
    if isinstance(exc, WorkspaceError):
        return exc

    exc_type = type(exc).__name__
    status = getattr(getattr(exc, "resp", None), "status", None)
    if status is not None:
        return WorkspaceError(
            f"Error de Google Workspace ({action}, HTTP {status}): {exc}"
        )
    if exc_type == "RefreshError":
        return WorkspaceError(
            f"El token OAuth expiró o fue revocado al ejecutar '{action}'. "
            "Si tu app de Google Cloud está en modo Testing (~7 días), elimina "
            "secrets/token.json o vuelve a autenticar."
        )
    return WorkspaceError(f"Error de Google Workspace ({action}): {exc}")


def load_or_refresh_credentials(
    credentials_path: Path | str,
    token_path: Path | str,
    scopes: Sequence[str],
    *,
    credentials_loader: Callable[[Path, Sequence[str]], Any] | None = None,
    token_refresher: Callable[[Any], None] | None = None,
    oauth_flow_runner: Callable[[Path, Sequence[str]], Any] | None = None,
    token_writer: Callable[[Path, Any], None] | None = None,
) -> Any:
    """Load cached OAuth 2.0 credentials, refresh if expired, or run Desktop re-consent flow."""
    creds_file = Path(credentials_path)
    token_file = Path(token_path)
    loader = credentials_loader or _default_credentials_loader
    refresher = token_refresher or _default_token_refresher
    flow_runner = oauth_flow_runner or _default_oauth_flow_runner
    writer = token_writer or _default_token_writer

    creds: Any = None
    needs_reconsent = False

    if token_file.is_file():
        try:
            creds = loader(token_file, scopes)
        except Exception:
            creds = None
            needs_reconsent = True

    if creds is not None and not _has_required_scopes(creds, scopes):
        creds = None
        needs_reconsent = True

    if creds is not None and getattr(creds, "valid", False):
        return creds

    if creds is not None and getattr(creds, "expired", False) and getattr(creds, "refresh_token", None):
        try:
            refresher(creds)
            writer(token_file, creds)
            return creds
        except Exception as exc:
            # Si falló el refresh (p. ej. RefreshError tras 7 días en modo Testing),
            # intenta re-consentimiento si existe credentials_path; si no, informa limpio.
            if not creds_file.is_file():
                raise _wrap_workspace_exception(exc, "oauth_refresh") from exc
            needs_reconsent = True
            creds = None

    if creds is None or needs_reconsent or not getattr(creds, "valid", False):
        if not creds_file.is_file():
            raise WorkspaceError(
                f"No se encontró el archivo de credenciales OAuth en '{creds_file}'. "
                "Descarga el JSON Desktop app (client_secret_*.json) desde Google Cloud "
                "y configura GOOGLE_CREDENTIALS_PATH."
            )
        try:
            creds = flow_runner(creds_file, scopes)
        except KeyboardInterrupt as exc:
            raise WorkspaceError("Autenticación OAuth cancelada por el usuario.") from exc
        except Exception as exc:
            raise WorkspaceError(
                f"Autenticación OAuth fallida o cancelada: {exc}"
            ) from exc

        writer(token_file, creds)

    return creds


class GoogleWorkspaceEngine:
    """Google Workspace (Gmail + Calendar) adapter implementing OpenJarvisEngine."""

    engine_name = "google-workspace"
    SUPPORTED_TOOLS = WORKSPACE_SUPPORTED_TOOLS

    def __init__(
        self,
        *,
        credentials_path: Path | str = DEFAULT_CREDENTIALS_PATH,
        token_path: Path | str = DEFAULT_TOKEN_PATH,
        read_only: bool = True,
        gmail_service: Any | None = None,
        calendar_service: Any | None = None,
        service_builder: Callable[[str, str, Any], Any] | None = None,
        credentials_provider: Callable[[], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        local_tz: tzinfo | None = None,
        max_body_chars: int = DEFAULT_MAX_BODY_CHARS,
    ) -> None:
        if max_body_chars <= 0:
            raise ValueError("max_body_chars must be positive.")

        self.credentials_path = Path(credentials_path)
        self.token_path = Path(token_path)
        self.read_only = bool(read_only)
        self.scopes = get_workspace_scopes(self.read_only)
        self._gmail_service = gmail_service
        self._calendar_service = calendar_service
        self._service_builder = service_builder or _default_service_builder
        self._credentials_provider = credentials_provider
        self._clock = clock if clock is not None else (lambda: datetime.now().astimezone())
        self._local_tz = local_tz
        self.max_body_chars = max_body_chars
        self._cached_creds: Any | None = None

    def _effective_local_tz(self) -> tzinfo:
        if self._local_tz is not None:
            return self._local_tz
        now = self._clock()
        if now.tzinfo is not None and now.utcoffset() is not None and now.tzinfo != timezone.utc:
            return now.tzinfo
        local_info = datetime.now().astimezone().tzinfo
        return local_info if local_info is not None else timezone.utc

    def _now_local(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("GoogleWorkspaceEngine clock must return a timezone-aware datetime.")
        return now.astimezone(self._effective_local_tz())

    def _get_credentials(self) -> Any:
        if self._cached_creds is not None and getattr(self._cached_creds, "valid", False):
            return self._cached_creds
        if self._credentials_provider is not None:
            self._cached_creds = self._credentials_provider()
        else:
            self._cached_creds = load_or_refresh_credentials(
                self.credentials_path,
                self.token_path,
                self.scopes,
            )
        return self._cached_creds

    def _get_gmail_service(self) -> Any:
        if self._gmail_service is None:
            creds = self._get_credentials()
            self._gmail_service = self._service_builder("gmail", "v1", creds)
        return self._gmail_service

    def _get_calendar_service(self) -> Any:
        if self._calendar_service is None:
            creds = self._get_credentials()
            self._calendar_service = self._service_builder("calendar", "v3", creds)
        return self._calendar_service

    def _ensure_write_allowed(self, tool_name: str) -> None:
        if self.read_only:
            raise PermissionError(
                f"Operación '{tool_name}' bloqueada: Google Workspace está en modo solo lectura "
                "(WORKSPACE_READ_ONLY=true). Cambia WORKSPACE_READ_ONLY=false en .env para habilitar escritura."
            )

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        del sandbox_dir  # Workspace operations do not write to local sandbox files.

        if tool_call.name == "gmail_search":
            raw_query = tool_call.args.get("query")
            raw_max = tool_call.args.get("max_results", 5)
            if not isinstance(raw_query, str):
                raise ValueError("gmail_search requires a string 'query' argument.")
            if isinstance(raw_max, bool) or not isinstance(raw_max, int):
                raise ValueError("gmail_search 'max_results' must be an integer.")
            return self.gmail_search(raw_query, max_results=raw_max)

        if tool_call.name == "gmail_read":
            raw_id = tool_call.args.get("message_id")
            if not isinstance(raw_id, str):
                raise ValueError("gmail_read requires a string 'message_id' argument.")
            return self.gmail_read(raw_id)

        if tool_call.name == "calendar_list_events":
            raw_min = tool_call.args.get("time_min")
            raw_max = tool_call.args.get("time_max")
            raw_limit = tool_call.args.get("max_results", 10)
            if raw_min is not None and not isinstance(raw_min, str):
                raise ValueError("calendar_list_events 'time_min' must be an ISO-8601 string or null.")
            if raw_max is not None and not isinstance(raw_max, str):
                raise ValueError("calendar_list_events 'time_max' must be an ISO-8601 string or null.")
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                raise ValueError("calendar_list_events 'max_results' must be an integer.")
            return self.calendar_list_events(
                time_min=raw_min,
                time_max=raw_max,
                max_results=raw_limit,
            )

        if tool_call.name == "gmail_draft":
            raw_to = tool_call.args.get("to")
            raw_subject = tool_call.args.get("subject")
            raw_body = tool_call.args.get("body")
            if not isinstance(raw_to, str):
                raise ValueError("gmail_draft requires a string 'to' argument.")
            if not isinstance(raw_subject, str):
                raise ValueError("gmail_draft requires a string 'subject' argument.")
            if not isinstance(raw_body, str):
                raise ValueError("gmail_draft requires a string 'body' argument.")
            return self.gmail_draft(raw_to, raw_subject, raw_body)

        if tool_call.name == "gmail_send":
            raw_to = tool_call.args.get("to")
            raw_subject = tool_call.args.get("subject")
            raw_body = tool_call.args.get("body")
            if not isinstance(raw_to, str):
                raise ValueError("gmail_send requires a string 'to' argument.")
            if not isinstance(raw_subject, str):
                raise ValueError("gmail_send requires a string 'subject' argument.")
            if not isinstance(raw_body, str):
                raise ValueError("gmail_send requires a string 'body' argument.")
            return self.gmail_send(raw_to, raw_subject, raw_body)

        if tool_call.name == "gmail_delete":
            raw_id = tool_call.args.get("message_id")
            if not isinstance(raw_id, str):
                raise ValueError("gmail_delete requires a string 'message_id' argument.")
            return self.gmail_delete(raw_id)

        if tool_call.name == "calendar_write":
            raw_summary = tool_call.args.get("summary")
            raw_start = tool_call.args.get("start_iso")
            raw_end = tool_call.args.get("end_iso")
            raw_desc = tool_call.args.get("description", "")
            raw_attendees = tool_call.args.get("attendees")
            if not isinstance(raw_summary, str):
                raise ValueError("calendar_write requires a string 'summary' argument.")
            if not isinstance(raw_start, str):
                raise ValueError("calendar_write requires a string 'start_iso' argument.")
            if not isinstance(raw_end, str):
                raise ValueError("calendar_write requires a string 'end_iso' argument.")
            if raw_desc is not None and not isinstance(raw_desc, str):
                raise ValueError("calendar_write 'description' must be a string.")
            if raw_attendees is not None and (
                not isinstance(raw_attendees, list)
                or any(not isinstance(item, str) for item in raw_attendees)
            ):
                raise ValueError("calendar_write 'attendees' must be a list of email strings or null.")
            return self.calendar_write(
                summary=raw_summary,
                start_iso=raw_start,
                end_iso=raw_end,
                description=raw_desc or "",
                attendees=raw_attendees,
            )

        raise ValueError(f"Unsupported tool for GoogleWorkspaceEngine: {tool_call.name}")

    def gmail_search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("gmail_search requires a non-empty query.")
        if max_results <= 0 or max_results > MAX_GMAIL_SEARCH_RESULTS:
            raise ValueError(f"gmail_search max_results must be between 1 and {MAX_GMAIL_SEARCH_RESULTS}.")

        try:
            service = self._get_gmail_service()
            listed = (
                service.users()
                .messages()
                .list(userId="me", q=cleaned_query, maxResults=max_results)
                .execute()
            )
            refs = listed.get("messages") or []
            messages: list[dict[str, Any]] = []
            for ref in refs:
                msg_id = str(ref.get("id", "")).strip()
                if not msg_id:
                    continue
                detail = (
                    service.users()
                    .messages()
                    .get(
                        userId="me",
                        id=msg_id,
                        format="metadata",
                        metadataHeaders=["From", "To", "Subject", "Date"],
                    )
                    .execute()
                )
                headers = _extract_headers(detail.get("payload") or {})
                messages.append(
                    {
                        "message_id": str(detail.get("id", msg_id)),
                        "thread_id": str(detail.get("threadId", "")),
                        "from": headers.get("from", ""),
                        "to": headers.get("to", ""),
                        "subject": headers.get("subject", ""),
                        "date": headers.get("date", ""),
                        "snippet": str(detail.get("snippet", "")),
                    }
                )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "gmail_search") from exc

        return {
            "engine": self.engine_name,
            "tool": "gmail_search",
            "query": cleaned_query,
            "count": len(messages),
            "messages": messages,
        }

    def gmail_read(self, message_id: str) -> dict[str, Any]:
        cleaned_id = _validate_no_header_injection(message_id, "message_id")
        if any(ch.isspace() for ch in cleaned_id):
            raise ValueError("Invalid message_id: must not contain whitespace.")

        try:
            service = self._get_gmail_service()
            detail = (
                service.users()
                .messages()
                .get(userId="me", id=cleaned_id, format="full")
                .execute()
            )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "gmail_read") from exc

        payload = detail.get("payload") or {}
        headers = _extract_headers(payload)
        body_text, truncated = extract_email_body(payload, max_chars=self.max_body_chars)
        return {
            "engine": self.engine_name,
            "tool": "gmail_read",
            "message_id": str(detail.get("id", cleaned_id)),
            "thread_id": str(detail.get("threadId", "")),
            "from": headers.get("from", ""),
            "to": headers.get("to", ""),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "body": body_text,
            "truncated": truncated,
        }

    def calendar_list_events(
        self,
        time_min: str | None = None,
        time_max: str | None = None,
        max_results: int = 10,
    ) -> dict[str, Any]:
        if max_results <= 0 or max_results > MAX_CALENDAR_LIST_RESULTS:
            raise ValueError(
                f"calendar_list_events max_results must be between 1 and {MAX_CALENDAR_LIST_RESULTS}."
            )

        local_tz = self._effective_local_tz()
        now_local = self._now_local()

        min_dt = (
            _parse_rfc3339_datetime(time_min, local_tz=local_tz, date_only_end_of_day=False)
            if time_min is not None and time_min.strip()
            else now_local
        )
        max_dt = (
            _parse_rfc3339_datetime(time_max, local_tz=local_tz, date_only_end_of_day=True)
            if time_max is not None and time_max.strip()
            else None
        )
        if max_dt is not None and max_dt <= min_dt:
            raise ValueError("calendar_list_events requires time_max > time_min.")

        min_rfc3339 = min_dt.astimezone(local_tz).isoformat(timespec="seconds")
        max_rfc3339 = (
            max_dt.astimezone(local_tz).isoformat(timespec="seconds")
            if max_dt is not None
            else None
        )

        list_kwargs: dict[str, Any] = {
            "calendarId": "primary",
            "timeMin": min_rfc3339,
            "maxResults": max_results,
            "singleEvents": True,
            "orderBy": "startTime",
        }
        if max_rfc3339 is not None:
            list_kwargs["timeMax"] = max_rfc3339

        try:
            service = self._get_calendar_service()
            response = service.events().list(**list_kwargs).execute()
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "calendar_list_events") from exc

        events: list[dict[str, Any]] = []
        for item in response.get("items") or []:
            start_obj = item.get("start") or {}
            end_obj = item.get("end") or {}
            raw_start = start_obj.get("dateTime") or start_obj.get("date")
            raw_end = end_obj.get("dateTime") or end_obj.get("date")
            raw_desc = str(item.get("description") or "")
            desc_truncated = len(raw_desc) > DEFAULT_MAX_DESCRIPTION_CHARS
            if desc_truncated:
                raw_desc = f"{raw_desc[:DEFAULT_MAX_DESCRIPTION_CHARS]}...[truncated]"
            attendees = [
                str(att.get("email", "")).strip()
                for att in (item.get("attendees") or [])
                if isinstance(att, dict) and att.get("email")
            ]
            events.append(
                {
                    "event_id": str(item.get("id", "")),
                    "summary": str(item.get("summary", "(sin título)")),
                    "start": raw_start,
                    "end": raw_end,
                    "start_local": _format_local_datetime_if_possible(raw_start, local_tz),
                    "end_local": _format_local_datetime_if_possible(raw_end, local_tz),
                    "location": str(item.get("location", "")),
                    "description": raw_desc,
                    "description_truncated": desc_truncated,
                    "attendees": attendees,
                    "html_link": str(item.get("htmlLink", "")),
                }
            )

        return {
            "engine": self.engine_name,
            "tool": "calendar_list_events",
            "time_min": min_rfc3339,
            "time_max": max_rfc3339,
            "local_offset": now_local.strftime("%z"),
            "count": len(events),
            "events": events,
        }

    def gmail_draft(self, to: str, subject: str, body: str) -> dict[str, Any]:
        """Create a Gmail draft via users.drafts.create without sending any email."""
        self._ensure_write_allowed("gmail_draft")
        valid_to = _validate_email_address(to, "to")
        valid_subject = _validate_no_header_injection(subject, "subject")
        if not body.strip():
            raise ValueError("gmail_draft requires a non-empty 'body'.")

        msg = EmailMessage()
        msg["To"] = valid_to
        msg["Subject"] = valid_subject
        msg.set_content(body)
        encoded_raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

        try:
            service = self._get_gmail_service()
            created = (
                service.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": encoded_raw}})
                .execute()
            )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "gmail_draft") from exc

        message_meta = created.get("message") if isinstance(created.get("message"), dict) else {}
        return {
            "engine": self.engine_name,
            "tool": "gmail_draft",
            "drafted": True,
            "sent": False,
            "draft_id": str(created.get("id", "")),
            "message_id": str(message_meta.get("id", "")),
            "to": valid_to,
            "subject": valid_subject,
        }

    def gmail_send(self, to: str, subject: str, body: str) -> dict[str, Any]:
        self._ensure_write_allowed("gmail_send")
        valid_to = _validate_email_address(to, "to")
        valid_subject = _validate_no_header_injection(subject, "subject")
        if not body.strip():
            raise ValueError("gmail_send requires a non-empty 'body'.")

        msg = EmailMessage()
        msg["To"] = valid_to
        msg["Subject"] = valid_subject
        msg.set_content(body)
        encoded_raw = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")

        try:
            service = self._get_gmail_service()
            sent = (
                service.users()
                .messages()
                .send(userId="me", body={"raw": encoded_raw})
                .execute()
            )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "gmail_send") from exc

        return {
            "engine": self.engine_name,
            "tool": "gmail_send",
            "sent": True,
            "message_id": str(sent.get("id", "")),
            "thread_id": str(sent.get("threadId", "")),
            "to": valid_to,
            "subject": valid_subject,
        }

    def gmail_delete(self, message_id: str) -> dict[str, Any]:
        """Move message to Gmail Trash via users.messages.trash (never permanent delete)."""
        self._ensure_write_allowed("gmail_delete")
        cleaned_id = _validate_no_header_injection(message_id, "message_id")
        if any(ch.isspace() for ch in cleaned_id):
            raise ValueError("Invalid message_id: must not contain whitespace.")

        try:
            service = self._get_gmail_service()
            trashed = (
                service.users()
                .messages()
                .trash(userId="me", id=cleaned_id)
                .execute()
            )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "gmail_delete") from exc

        return {
            "engine": self.engine_name,
            "tool": "gmail_delete",
            "trashed": True,
            "permanent_delete": False,
            "message_id": str(trashed.get("id", cleaned_id)),
        }

    def calendar_write(
        self,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        attendees: list[str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_write_allowed("calendar_write")
        cleaned_summary = _validate_no_header_injection(summary, "summary")
        local_tz = self._effective_local_tz()

        start_dt = _parse_rfc3339_datetime(
            start_iso,
            local_tz=local_tz,
            allow_date_only=False,
        )
        end_dt = _parse_rfc3339_datetime(
            end_iso,
            local_tz=local_tz,
            allow_date_only=False,
        )
        if end_dt <= start_dt:
            raise ValueError("calendar_write requires end_iso > start_iso.")

        event_body: dict[str, Any] = {
            "summary": cleaned_summary,
            "start": {"dateTime": start_dt.isoformat(timespec="seconds")},
            "end": {"dateTime": end_dt.isoformat(timespec="seconds")},
        }
        if description.strip():
            event_body["description"] = description.strip()
        if attendees:
            validated_attendees = [
                {"email": _validate_email_address(email, "attendees")}
                for email in attendees
            ]
            event_body["attendees"] = validated_attendees

        try:
            service = self._get_calendar_service()
            created = (
                service.events()
                .insert(calendarId="primary", body=event_body)
                .execute()
            )
        except (ValueError, PermissionError):
            raise
        except Exception as exc:
            raise _wrap_workspace_exception(exc, "calendar_write") from exc

        return {
            "engine": self.engine_name,
            "tool": "calendar_write",
            "created": True,
            "event_id": str(created.get("id", "")),
            "summary": str(created.get("summary", cleaned_summary)),
            "start": start_dt.isoformat(timespec="seconds"),
            "end": end_dt.isoformat(timespec="seconds"),
            "html_link": str(created.get("htmlLink", "")),
        }
