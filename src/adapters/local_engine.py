from __future__ import annotations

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

ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
DEFAULT_SHELL_TIMEOUT_SECONDS = 15
MAX_SHELL_OUTPUT_CHARS = 8000

UrlOpener = Callable[[str], bool]
ScreenshotCapturer = Callable[[Path], dict[str, int]]
CommandRunner = Callable[[str, Path, int], subprocess.CompletedProcess[str]]


def _default_url_opener(url: str) -> bool:
    return bool(webbrowser.open(url, new=2))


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
    ) -> None:
        if shell_timeout_seconds <= 0:
            raise ValueError("shell_timeout_seconds must be positive.")
        self._url_opener = url_opener if url_opener is not None else _default_url_opener
        self._screenshot_capturer = (
            screenshot_capturer if screenshot_capturer is not None else _default_screenshot_capturer
        )
        self._command_runner = (
            command_runner if command_runner is not None else _default_command_runner
        )
        self.shell_timeout_seconds = shell_timeout_seconds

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
