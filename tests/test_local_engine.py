from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import ToolCall


def test_browser_open_url_allows_http_and_https(tmp_path: Path) -> None:
    opened_urls: list[str] = []
    engine = LocalDesktopEngine(url_opener=lambda url: (opened_urls.append(url) or True))
    sandbox = tmp_path / ".sandbox"

    for valid_url in ("http://example.org", "https://www.youtube.com/watch?v=abc123"):
        result = engine.execute(
            ToolCall(name="browser_open_url", args={"url": valid_url}),
            sandbox,
        )
        assert result["tool"] == "browser_open_url"
        assert result["url"] == valid_url
        assert result["opened"] is True

    assert opened_urls == ["http://example.org", "https://www.youtube.com/watch?v=abc123"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "ftp://example.org/file.txt",
        "mailto:test@example.com",
        "www.youtube.com",
        "https://",
        "   ",
        "https://example.org\nmalicious",
    ],
)
def test_browser_open_url_rejects_non_http_schemes(tmp_path: Path, bad_url: str) -> None:
    opened_urls: list[str] = []
    engine = LocalDesktopEngine(url_opener=lambda url: (opened_urls.append(url) or True))

    with pytest.raises(ValueError):
        engine.execute(
            ToolCall(name="browser_open_url", args={"url": bad_url}),
            tmp_path / ".sandbox",
        )

    assert opened_urls == []


def test_screen_capture_local_saves_inside_sandbox_screenshots(tmp_path: Path) -> None:
    captured_paths: list[Path] = []

    def fake_capture(target_path: Path) -> dict[str, int]:
        target_path.write_bytes(b"\x89PNG\r\n\x1a\nfakedata")
        captured_paths.append(target_path)
        return {"width": 1920, "height": 1080, "bytes": target_path.stat().st_size}

    engine = LocalDesktopEngine(screenshot_capturer=fake_capture)
    sandbox = tmp_path / ".sandbox"
    expected_dir = (sandbox / "screenshots").resolve()

    default_res = engine.execute(ToolCall(name="screen_capture_local", args={}), sandbox)
    custom_res = engine.execute(
        ToolCall(name="screen_capture_local", args={"filename": "captura_demo.png"}),
        sandbox,
    )

    assert len(captured_paths) == 2
    for saved in captured_paths:
        assert saved.parent == expected_dir
        assert saved.suffix == ".png"
        assert saved.is_file()

    assert Path(default_res["path"]).parent == expected_dir
    assert Path(custom_res["path"]) == expected_dir / "captura_demo.png"
    assert custom_res["width"] == 1920
    assert custom_res["height"] == 1080


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../escape.png",
        "..\\escape.png",
        "sub/escape.png",
        "sub\\escape.png",
        "C:\\Windows\\escape.png",
        "/etc/passwd.png",
        "not_a_png.jpg",
        "evil\x00.png",
    ],
)
def test_screen_capture_local_blocks_path_traversal_and_invalid_names(
    tmp_path: Path,
    bad_filename: str,
) -> None:
    captured_paths: list[Path] = []

    def fake_capture(target_path: Path) -> dict[str, int]:
        captured_paths.append(target_path)
        return {"width": 100, "height": 100, "bytes": 10}

    engine = LocalDesktopEngine(screenshot_capturer=fake_capture)

    with pytest.raises(ValueError):
        engine.execute(
            ToolCall(name="screen_capture_local", args={"filename": bad_filename}),
            tmp_path / ".sandbox",
        )

    assert captured_paths == []


def test_shell_exec_runs_with_timeout_and_captures_output(tmp_path: Path) -> None:
    recorded_invocations: list[tuple[str, Path, int]] = []

    def fake_runner(command: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        recorded_invocations.append((command, cwd, timeout))
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="Python 3.14.7\n",
            stderr="",
        )

    engine = LocalDesktopEngine(command_runner=fake_runner, shell_timeout_seconds=15)
    sandbox = tmp_path / ".sandbox"

    result = engine.execute(
        ToolCall(name="shell_exec", args={"command": "python --version"}, is_high_impact=True),
        sandbox,
    )

    assert recorded_invocations == [("python --version", sandbox.resolve(), 15)]
    assert result["tool"] == "shell_exec"
    assert result["returncode"] == 0
    assert result["stdout"] == "Python 3.14.7\n"
    assert result["stderr"] == ""
    assert result["timed_out"] is False


def test_shell_exec_handles_timeout_expired(tmp_path: Path) -> None:
    def fake_timeout(command: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=command, timeout=timeout, output="partial", stderr="slow")

    engine = LocalDesktopEngine(command_runner=fake_timeout, shell_timeout_seconds=15)

    result = engine.execute(
        ToolCall(name="shell_exec", args={"command": "long_cmd"}, is_high_impact=True),
        tmp_path / ".sandbox",
    )

    assert result["timed_out"] is True
    assert result["returncode"] is None
    assert result["stdout"] == "partial"
    assert result["stderr"] == "slow"


def test_unknown_tool_raises_value_error(tmp_path: Path) -> None:
    engine = LocalDesktopEngine()
    with pytest.raises(ValueError, match="Unsupported tool"):
        engine.execute(ToolCall(name="unknown_tool", args={}), tmp_path / ".sandbox")
