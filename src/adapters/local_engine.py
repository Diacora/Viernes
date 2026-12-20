from __future__ import annotations

import os
import subprocess
import webbrowser
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mss
import mss.tools

from src.adapters.openjarvis_runner import ToolCall
from src.memory.store import _DATE_ONLY_RE, _UNSET, MemoryStore, _Unset

ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
DEFAULT_SHELL_TIMEOUT_SECONDS = 15
MAX_SHELL_OUTPUT_CHARS = 8000

UrlOpener = Callable[[str], bool]
BrowserLauncher = Callable[[list[str]], Any]
ScreenshotCapturer = Callable[[Path], dict[str, int]]
CommandRunner = Callable[[str, Path, int], subprocess.CompletedProcess[str]]


def _default_url_opener(url: str) -> bool:
    return bool(webbrowser.open(url, new=2))


def _default_browser_launcher(argv: list[str]) -> subprocess.Popen[Any]:
    return subprocess.Popen(argv, shell=False)


def _default_screenshot_capturer(target_path: Path) -> dict[str, int]:
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        mss.tools.to_png(shot.rgb, shot.size, output=str(target_path))
        return {
            "width": int(shot.width),
            "height": int(shot.height),
            "bytes": target_path.stat().st_size,
        }


def _default_command_runner(
    command: str,
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        shell=True,
        cwd=str(cwd),
        timeout=timeout,
        capture_output=True,
        text=True,
    )


def _truncate_output(text: str | None, limit: int = MAX_SHELL_OUTPUT_CHARS) -> tuple[str, bool]:
    if not text:
        return "", False
    if len(text) <= limit:
        return text, False
    return f"{text[:limit]}\n...[truncated]", True


def _validate_browser_profile(profile: str | None) -> str | None:
    if profile is None:
        return None
    cleaned = profile.strip()
    if not cleaned:
        return None
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ValueError("Invalid browser profile: contains control characters.")
    if cleaned.startswith("-"):
        raise ValueError("Invalid browser profile: must not start with '-'.")
    return cleaned


class LocalDesktopEngine:
    """Real desktop tool engine implementing the OpenJarvisEngine protocol.

    Always execute through ViernesRunner so high-impact tools (such as shell_exec)
    remain gated behind ApprovalVerifier and AuditLogger.
    """

    engine_name = "local-desktop"

    def __init__(
        self,
        *,
        url_opener: UrlOpener | None = None,
        screenshot_capturer: ScreenshotCapturer | None = None,
        command_runner: CommandRunner | None = None,
        shell_timeout_seconds: int = DEFAULT_SHELL_TIMEOUT_SECONDS,
        memory_store: MemoryStore | None = None,
        browser_executable: str | Path | None = None,
        browser_profile: str | None = None,
        browser_launcher: BrowserLauncher | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if shell_timeout_seconds <= 0:
            raise ValueError("shell_timeout_seconds must be positive.")
        self._has_custom_url_opener = url_opener is not None
        self._url_opener = url_opener if url_opener is not None else _default_url_opener
        self._browser_launcher = (
            browser_launcher if browser_launcher is not None else _default_browser_launcher
        )
        self._explicit_browser_executable = (
            str(browser_executable).strip() if browser_executable is not None else None
        )
        self._explicit_browser_profile = _validate_browser_profile(browser_profile)
        self._screenshot_capturer = (
            screenshot_capturer if screenshot_capturer is not None else _default_screenshot_capturer
        )
        self._command_runner = (
            command_runner if command_runner is not None else _default_command_runner
        )
        self.shell_timeout_seconds = shell_timeout_seconds
        self.memory_store = memory_store
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))

    def _require_memory_store(self) -> MemoryStore:
        if self.memory_store is None:
            raise ValueError("MemoryStore is not configured on LocalDesktopEngine.")
        return self.memory_store

    def _resolve_browser_target(self) -> tuple[Path | None, str | None]:
        raw_exe: str | None
        raw_profile: str | None

        if self._explicit_browser_executable is not None:
            raw_exe = self._explicit_browser_executable
            raw_profile = self._explicit_browser_profile
        elif not self._has_custom_url_opener:
            raw_exe = os.getenv("BROWSER_PATH", "").strip() or None
            raw_profile = (
                self._explicit_browser_profile
                if self._explicit_browser_profile is not None
                else _validate_browser_profile(os.getenv("BROWSER_PROFILE"))
            )
        else:
            return None, None

        if not raw_exe:
            return None, None

        exe_path = Path(raw_exe)
        if not exe_path.is_file():
            raise ValueError(f"Configured browser executable does not exist: {exe_path}")
        return exe_path, raw_profile

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        resolved_sandbox = sandbox_dir.resolve()
        resolved_sandbox.mkdir(parents=True, exist_ok=True)

        if tool_call.name == "browser_open_url":
            raw_url = tool_call.args.get("url")
            if not isinstance(raw_url, str):
                raise ValueError("browser_open_url requires a string 'url' argument.")
            return self.browser_open_url(raw_url)

        if tool_call.name == "screen_capture_local":
            raw_filename = tool_call.args.get("filename")
            if raw_filename is not None and not isinstance(raw_filename, str):
                raise ValueError("screen_capture_local 'filename' must be a string or null.")
            return self.screen_capture_local(resolved_sandbox, raw_filename)

        if tool_call.name == "shell_exec":
            raw_command = tool_call.args.get("command")
            if not isinstance(raw_command, str):
                raise ValueError("shell_exec requires a string 'command' argument.")
            return self.shell_exec(raw_command, resolved_sandbox)

        if tool_call.name == "memory_save":
            raw_content = tool_call.args.get("content")
            raw_category = tool_call.args.get("category", "general")
            if not isinstance(raw_content, str):
                raise ValueError("memory_save requires a string 'content' argument.")
            if raw_category is not None and not isinstance(raw_category, str):
                raise ValueError("memory_save 'category' must be a string.")
            return self.memory_save(raw_content, category=raw_category or "general")

        if tool_call.name == "memory_search":
            raw_query = tool_call.args.get("query")
            raw_limit = tool_call.args.get("limit", 10)
            if raw_query is not None and not isinstance(raw_query, str):
                raise ValueError("memory_search 'query' must be a string or null.")
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                raise ValueError("memory_search 'limit' must be an integer.")
            return self.memory_search(query=raw_query, limit=raw_limit)

        if tool_call.name == "reminder_create":
            raw_title = tool_call.args.get("title")
            raw_due = tool_call.args.get("due_at_utc")
            raw_recurrence = tool_call.args.get("recurrence")
            raw_all_day = tool_call.args.get("all_day", False)
            if not isinstance(raw_title, str):
                raise ValueError("reminder_create requires a string 'title' argument.")
            if not isinstance(raw_due, str):
                raise ValueError("reminder_create requires an ISO-8601 string 'due_at_utc'.")
            if raw_recurrence is not None and not isinstance(raw_recurrence, str):
                raise ValueError("reminder_create 'recurrence' must be 'yearly' or null.")
            if not isinstance(raw_all_day, bool):
                raise ValueError("reminder_create 'all_day' must be a boolean.")
            return self.reminder_create(
                raw_title,
                raw_due,
                recurrence=raw_recurrence,
                all_day=raw_all_day,
            )

        if tool_call.name == "reminder_update":
            raw_id = tool_call.args.get("reminder_id")
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError("reminder_update requires an integer 'reminder_id'.")

            raw_title = tool_call.args.get("title")
            if raw_title is not None and not isinstance(raw_title, str):
                raise ValueError("reminder_update 'title' must be a string.")

            raw_due = tool_call.args.get("due_at_utc")
            if raw_due is not None and not isinstance(raw_due, str):
                raise ValueError("reminder_update 'due_at_utc' must be an ISO-8601 string.")

            raw_all_day = tool_call.args.get("all_day", False)
            if not isinstance(raw_all_day, bool):
                raise ValueError("reminder_update 'all_day' must be a boolean.")

            parsed_recurrence: str | None | _Unset = _UNSET
            if "recurrence" in tool_call.args:
                raw_rec = tool_call.args["recurrence"]
                if raw_rec is None:
                    parsed_recurrence = None
                elif isinstance(raw_rec, str):
                    cleaned_rec = raw_rec.strip().lower()
                    parsed_recurrence = None if cleaned_rec in {"", "none"} else raw_rec
                else:
                    raise ValueError(
                        "reminder_update 'recurrence' must be 'yearly', 'none', or null."
                    )

            return self.reminder_update(
                raw_id,
                title=raw_title,
                due_at_utc=raw_due,
                recurrence=parsed_recurrence,
                all_day=raw_all_day,
            )

        if tool_call.name == "reminder_delete":
            raw_id = tool_call.args.get("reminder_id")
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError("reminder_delete requires an integer 'reminder_id'.")
            return self.reminder_delete(raw_id)

        if tool_call.name == "reminder_list":
            raw_only_due = tool_call.args.get("only_due", False)
            raw_limit = tool_call.args.get("limit", 20)
            if not isinstance(raw_only_due, bool):
                raise ValueError("reminder_list 'only_due' must be a boolean.")
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                raise ValueError("reminder_list 'limit' must be an integer.")
            return self.reminder_list(only_due=raw_only_due, limit=raw_limit)

        if tool_call.name == "reminder_done":
            raw_id = tool_call.args.get("reminder_id")
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError("reminder_done requires an integer 'reminder_id'.")
            return self.reminder_done(raw_id)

        raise ValueError(f"Unsupported tool for LocalDesktopEngine: {tool_call.name}")

    def browser_open_url(self, url: str) -> dict[str, Any]:
        normalized = url.strip()
        if not normalized or any(ch.isspace() or ord(ch) < 32 for ch in normalized):
            raise ValueError("URL must be a non-empty string without whitespace or control chars.")

        parsed = urlparse(normalized)
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_URL_SCHEMES:
            raise ValueError(
                f"Rejected URL scheme '{parsed.scheme or 'none'}': only http:// and https:// are allowed."
            )
        if not parsed.netloc:
            raise ValueError("URL must include a valid host (netloc).")

        exe_path, profile = self._resolve_browser_target()
        if exe_path is not None:
            argv = [str(exe_path)]
            if profile is not None:
                if "firefox" in exe_path.stem.lower():
                    argv.extend(["-P", profile])
                else:
                    argv.append(f"--profile-directory={profile}")
            argv.append(normalized)
            self._browser_launcher(argv)
            return {
                "engine": self.engine_name,
                "tool": "browser_open_url",
                "url": normalized,
                "opened": True,
                "browser": exe_path.name,
                "profile": profile,
            }

        opened = bool(self._url_opener(normalized))
        return {
            "engine": self.engine_name,
            "tool": "browser_open_url",
            "url": normalized,
            "opened": opened,
        }

    def _resolve_screenshot_path(self, sandbox_dir: Path, filename: str | None) -> Path:
        screenshots_dir = (sandbox_dir / "screenshots").resolve()
        screenshots_dir.mkdir(parents=True, exist_ok=True)

        if filename is None or not filename.strip():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            return screenshots_dir / f"screenshot_{stamp}.png"

        cleaned = filename.strip()
        if "\x00" in cleaned:
            raise ValueError("Invalid screenshot filename: contains null byte.")

        candidate_input = Path(cleaned)
        if candidate_input.is_absolute() or candidate_input.drive:
            raise ValueError("Screenshot filename must be a simple relative name inside screenshots/.")
        if "/" in cleaned or "\\" in cleaned or ".." in candidate_input.parts:
            raise ValueError("Path traversal or subdirectories are forbidden in screenshot filename.")

        if candidate_input.suffix.lower() != ".png":
            raise ValueError("Screenshot filename must end with '.png'.")

        target = (screenshots_dir / candidate_input.name).resolve()
        if not target.is_relative_to(screenshots_dir) or target.parent != screenshots_dir:
            raise ValueError("Screenshot target escaped .sandbox/screenshots/ directory.")

        return target

    def screen_capture_local(
        self,
        sandbox_dir: Path,
        filename: str | None = None,
    ) -> dict[str, Any]:
        target_path = self._resolve_screenshot_path(sandbox_dir, filename)
        metadata = self._screenshot_capturer(target_path)
        return {
            "engine": self.engine_name,
            "tool": "screen_capture_local",
            "path": str(target_path),
            "width": metadata.get("width"),
            "height": metadata.get("height"),
            "bytes": metadata.get("bytes"),
        }

    def shell_exec(self, command: str, sandbox_dir: Path) -> dict[str, Any]:
        cleaned = command.strip()
        if not cleaned:
            raise ValueError("shell_exec requires a non-empty command.")

        try:
            completed = self._command_runner(cleaned, sandbox_dir, self.shell_timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stdout_text, out_trunc = _truncate_output(raw_out)
            stderr_text, err_trunc = _truncate_output(raw_err)
            return {
                "engine": self.engine_name,
                "tool": "shell_exec",
                "command": cleaned,
                "returncode": None,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "timed_out": True,
                "truncated": out_trunc or err_trunc,
            }

        stdout_text, out_trunc = _truncate_output(completed.stdout)
        stderr_text, err_trunc = _truncate_output(completed.stderr)
        return {
            "engine": self.engine_name,
            "tool": "shell_exec",
            "command": cleaned,
            "returncode": completed.returncode,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "timed_out": False,
            "truncated": out_trunc or err_trunc,
        }

    def memory_save(self, content: str, category: str = "general") -> dict[str, Any]:
        store = self._require_memory_store()
        record = store.remember(content, category=category)
        return {
            "engine": self.engine_name,
            "tool": "memory_save",
            "memory": record,
        }

    def memory_search(self, query: str | None = None, limit: int = 10) -> dict[str, Any]:
        store = self._require_memory_store()
        items = store.recall(query=query, limit=limit)
        return {
            "engine": self.engine_name,
            "tool": "memory_search",
            "memories": items,
            "count": len(items),
        }

    def reminder_create(
        self,
        title: str,
        due_at_utc: str,
        recurrence: str | None = None,
        *,
        all_day: bool = False,
    ) -> dict[str, Any]:
        store = self._require_memory_store()
        if _DATE_ONLY_RE.fullmatch(due_at_utc.strip()) and not all_day:
            raise ValueError(
                "Falta la hora en 'due_at_utc' (se recibió solo la fecha YYYY-MM-DD con "
                "all_day=False). Pregunta al usuario a qué hora lo quiere o si lo prefiere "
                "de todo el día (all_day=True)."
            )
        record = store.add_reminder(title=title, due_at_utc=due_at_utc, recurrence=recurrence)
        return {
            "engine": self.engine_name,
            "tool": "reminder_create",
            "reminder": record,
        }

    def reminder_update(
        self,
        reminder_id: int,
        *,
        title: str | None = None,
        due_at_utc: str | None = None,
        recurrence: str | None | _Unset = _UNSET,
        all_day: bool = False,
    ) -> dict[str, Any]:
        store = self._require_memory_store()
        if due_at_utc is not None and _DATE_ONLY_RE.fullmatch(due_at_utc.strip()) and not all_day:
            raise ValueError(
                "Falta la hora en 'due_at_utc' (se recibió solo la fecha YYYY-MM-DD con "
                "all_day=False). Pregunta al usuario a qué hora lo quiere o si lo prefiere "
                "de todo el día (all_day=True)."
            )
        updated = store.update_reminder(
            reminder_id,
            title=title,
            due_at_utc=due_at_utc,
            recurrence=recurrence,
        )
        return {
            "engine": self.engine_name,
            "tool": "reminder_update",
            "reminder_id": reminder_id,
            "updated": updated is not None,
            "reminder": updated,
        }

    def reminder_delete(self, reminder_id: int) -> dict[str, Any]:
        store = self._require_memory_store()
        deleted = store.delete_reminder(reminder_id)
        return {
            "engine": self.engine_name,
            "tool": "reminder_delete",
            "reminder_id": reminder_id,
            "deleted": deleted,
        }

    def reminder_list(self, only_due: bool = False, limit: int = 20) -> dict[str, Any]:
        store = self._require_memory_store()
        if only_due:
            items = store.list_due_reminders(now_utc=self._clock())[:limit]
        else:
            items = store.list_reminders(status="pending", limit=limit)
        return {
            "engine": self.engine_name,
            "tool": "reminder_list",
            "reminders": items,
            "count": len(items),
            "only_due": only_due,
        }

    def reminder_done(self, reminder_id: int) -> dict[str, Any]:
        store = self._require_memory_store()
        marked = store.mark_reminder_done(reminder_id)
        return {
            "engine": self.engine_name,
            "tool": "reminder_done",
            "reminder_id": reminder_id,
            "marked_done": marked,
        }
