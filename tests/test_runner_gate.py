from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.adapters.openjarvis_runner import (
    ExecutionResult,
    OpenJarvisAdapterHook,
    OpenJarvisConfig,
    ToolCall,
    ViernesRunner,
    load_openjarvis_config,
)
from src.config_loader import load_policies
from src.gate.models import ApprovalChannel, ApprovalRequest, ApprovalStatus
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 12, 19, 18, 30, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current += timedelta(seconds=seconds)


class SpyEngine:
    engine_name = "spy-sandbox"

    def __init__(self) -> None:
        self.calls: list[tuple[ToolCall, Path]] = []

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.calls.append((tool_call, sandbox_dir))
        return {
            "engine": self.engine_name,
            "tool": tool_call.name,
            "args": dict(tool_call.args),
            "call_index": len(self.calls),
        }


def _read_audit_entries(log_path: Path) -> list[dict[str, Any]]:
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _wrong_code(valid_code: str) -> str:
    return "000000" if valid_code != "000000" else "999999"


def _build_runner(
    tmp_path: Path,
    *,
    with_notifier: bool = True,
) -> tuple[ViernesRunner, SpyEngine, FakeClock, Path, dict[str, str], OpenJarvisConfig]:
    policy = load_policies().approval
    oj_config = load_openjarvis_config()
    log_path = tmp_path / "audit.jsonl"
    sandbox_dir = tmp_path / ".sandbox"
    clock = FakeClock()
    audit_logger = AuditLogger(log_path=log_path)
    verifier = ApprovalVerifier(policy=policy, audit_logger=audit_logger, clock=clock)
    spy_engine = SpyEngine()
    delivered: dict[str, str] = {}

    def notifier(request: ApprovalRequest, plain_code: str) -> None:
        delivered[request.id] = plain_code

    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_config,
        engine=spy_engine,
        challenge_notifier=notifier if with_notifier else None,
        sandbox_dir=sandbox_dir,
    )
    return runner, spy_engine, clock, log_path, delivered, oj_config


def test_safe_action_executes_without_challenge(tmp_path: Path) -> None:
    runner, spy_engine, _, log_path, delivered, _ = _build_runner(tmp_path)

    for safe_tool in (
        ToolCall(name="browser_open_url", args={"url": "https://example.org"}, is_high_impact=False),
        ToolCall(name="screen_capture_local", args={"region": "active"}, is_high_impact=False),
    ):
        result = runner.submit(safe_tool)
        assert result.executed is True
        assert result.status == "EXECUTED"
        assert result.challenge is None
        assert result.request is None
        assert result.output is not None
        assert result.output["tool"] == safe_tool.name

    assert len(spy_engine.calls) == 2
    assert delivered == {}

    entries = _read_audit_entries(log_path)
    assert len(entries) == 2
    assert all(entry["approved"] is True for entry in entries)
    assert all(entry["reason"] == "low_impact_auto_allowed" for entry in entries)


def test_high_impact_policy_forces_challenge_and_never_exposes_code_in_result(
    tmp_path: Path,
) -> None:
    policy = load_policies().approval
    base_config = load_openjarvis_config()
    custom_config = OpenJarvisConfig(
        repository=base_config.repository,
        pinned_ref=base_config.pinned_ref,
        high_impact_tools=["shell_exec", "gmail_send", "github_repo_delete", "browser_submit"],
        sandbox_dir=base_config.sandbox_dir,
    )
    audit_logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    verifier = ApprovalVerifier(policy=policy, audit_logger=audit_logger, clock=FakeClock())
    spy_engine = SpyEngine()
    delivered: dict[str, str] = {}
    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=custom_config,
        engine=spy_engine,
        challenge_notifier=lambda req, code: delivered.__setitem__(req.id, code),
        sandbox_dir=tmp_path / ".sandbox",
    )

    assert "simulated_code" not in ExecutionResult.model_fields
    assert "plain_code" not in ExecutionResult.model_fields

    for tool_name in ("shell_exec", "gmail_send", "github_repo_delete", "browser_submit"):
        result = runner.submit(ToolCall(name=tool_name, args={"demo": True}, is_high_impact=False))
        assert result.executed is False
        assert result.status == "PENDING_APPROVAL"
        assert result.request_id is not None
        assert result.request_id in delivered

        plain_code = delivered[result.request_id]
        assert plain_code not in result.model_dump_json()

    assert spy_engine.calls == []


def test_high_impact_not_executed_when_rejected_or_low_confidence_then_executes_on_dtmf(
    tmp_path: Path,
) -> None:
    runner, spy_engine, _, log_path, delivered, _ = _build_runner(tmp_path)
    policy = load_policies().approval

    pending = runner.submit(
        ToolCall(
            name="gmail_send",
            args={"to": "user@example.com"},
            is_high_impact=True,
        )
    )
    assert pending.request_id is not None
    plain_code = delivered[pending.request_id]

    wrong_result = runner.verify_attempt(
        request_id=pending.request_id,
        code=_wrong_code(plain_code),
        channel=ApprovalChannel.DTMF,
    )
    assert wrong_result.executed is False
    assert wrong_result.decision is not None
    assert wrong_result.decision.approved is False
    assert spy_engine.calls == []

    low_conf_result = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.VOICE,
        stt_confidence=max(0.0, policy.min_stt_confidence - 0.2),
    )
    assert low_conf_result.executed is False
    assert low_conf_result.decision is not None
    assert low_conf_result.decision.approved is False
    assert low_conf_result.decision.require_dtmf_fallback is True
    assert low_conf_result.challenge is not None
    assert low_conf_result.challenge.attempts == 1
    assert spy_engine.calls == []

    approved_result = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.DTMF,
    )
    assert approved_result.executed is True
    assert approved_result.status == "EXECUTED"
    assert approved_result.decision is not None
    assert approved_result.decision.approved is True
    assert approved_result.output is not None
    assert approved_result.output["tool"] == "gmail_send"
    assert len(spy_engine.calls) == 1

    raw_log = log_path.read_text(encoding="utf-8")
    assert plain_code not in raw_log
    entries = _read_audit_entries(log_path)
    assert len(entries) == 3
    assert [entry["approved"] for entry in entries] == [False, False, True]
    assert entries[1]["reason"] == "low_stt_confidence"
    assert entries[2]["channel"] == "dtmf"


def test_high_impact_not_executed_when_expired(tmp_path: Path) -> None:
    runner, spy_engine, clock, log_path, delivered, _ = _build_runner(tmp_path)
    policy = load_policies().approval

    pending = runner.submit(
        ToolCall(name="write_outside_sandbox", args={"path": "/tmp/demo"}, is_high_impact=True)
    )
    assert pending.request_id is not None
    plain_code = delivered[pending.request_id]

    clock.advance(policy.ttl_seconds)

    expired_result = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.DTMF,
    )
    assert expired_result.executed is False
    assert expired_result.status == ApprovalStatus.EXPIRED.value
    assert expired_result.decision is not None
    assert expired_result.decision.approved is False
    assert expired_result.decision.reason == "challenge_expired"
    assert spy_engine.calls == []

    entries = _read_audit_entries(log_path)
    assert len(entries) == 1
    assert entries[0]["approved"] is False
    assert entries[0]["reason"] == "challenge_expired"


def test_high_impact_not_executed_when_max_attempts_exhausted(tmp_path: Path) -> None:
    runner, spy_engine, _, log_path, delivered, _ = _build_runner(tmp_path)
    policy = load_policies().approval

    pending = runner.submit(
        ToolCall(name="shell_exec", args={"command": "echo test"}, is_high_impact=True)
    )
    assert pending.request_id is not None
    plain_code = delivered[pending.request_id]
    bad_code = _wrong_code(plain_code)

    for _ in range(policy.max_attempts):
        attempt = runner.verify_attempt(
            request_id=pending.request_id,
            code=bad_code,
            channel=ApprovalChannel.DTMF,
        )
        assert attempt.executed is False

    final_attempt = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.DTMF,
    )
    assert final_attempt.executed is False
    assert final_attempt.status == ApprovalStatus.DENIED.value
    assert final_attempt.decision is not None
    assert final_attempt.decision.approved is False
    assert final_attempt.decision.reason == "max_attempts_exceeded"
    assert spy_engine.calls == []

    entries = _read_audit_entries(log_path)
    assert len(entries) == policy.max_attempts + 1
    assert entries[-1]["reason"] == "max_attempts_exceeded"


def test_high_impact_executes_once_on_high_confidence_voice_and_blocks_replay(
    tmp_path: Path,
) -> None:
    runner, spy_engine, _, log_path, delivered, _ = _build_runner(tmp_path)
    policy = load_policies().approval

    pending = runner.submit(
        ToolCall(name="github_repo_create", args={"repo": "demo-repo"}, is_high_impact=True)
    )
    assert pending.request_id is not None
    plain_code = delivered[pending.request_id]

    approved = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.VOICE,
        stt_confidence=policy.min_stt_confidence,
    )
    assert approved.executed is True
    assert approved.status == "EXECUTED"
    assert approved.output is not None
    assert approved.output["tool"] == "github_repo_create"
    assert len(spy_engine.calls) == 1

    replay = runner.verify_attempt(
        request_id=pending.request_id,
        code=plain_code,
        channel=ApprovalChannel.DTMF,
    )
    assert replay.executed is False
    assert replay.decision is not None
    assert replay.decision.approved is False
    assert replay.decision.reason == "challenge_already_used"
    assert len(spy_engine.calls) == 1

    entries = _read_audit_entries(log_path)
    assert len(entries) == 2
    assert entries[0]["approved"] is True
    assert entries[0]["channel"] == "voice"
    assert entries[1]["approved"] is False
    assert entries[1]["reason"] == "challenge_already_used"
    assert plain_code not in log_path.read_text(encoding="utf-8")


def test_high_impact_fails_closed_without_challenge_notifier(tmp_path: Path) -> None:
    runner, spy_engine, _, _, _, _ = _build_runner(tmp_path, with_notifier=False)

    with pytest.raises(RuntimeError, match="challenge_notifier"):
        runner.submit(ToolCall(name="gui_click", args={"x": 100, "y": 200}, is_high_impact=True))

    assert spy_engine.calls == []


def test_openjarvis_config_multidomain_tools_pin_policy_and_hook(tmp_path: Path) -> None:
    config = load_openjarvis_config()
    assert config.high_impact_tools == ["shell_exec"]
    assert "browser_open_url" not in config.high_impact_tools
    assert "screen_capture_local" not in config.high_impact_tools
    assert config.is_pinned_to_concrete_ref() is False

    for forbidden_ref in ("main", "master", "HEAD", "latest", "refs/heads/main"):
        with pytest.raises(ValidationError):
            OpenJarvisConfig(
                repository=config.repository,
                pinned_ref=forbidden_ref,
                high_impact_tools=config.high_impact_tools,
                sandbox_dir=config.sandbox_dir,
            )

    unpinned_hook = OpenJarvisAdapterHook(config=config)
    with pytest.raises(RuntimeError, match="placeholder"):
        unpinned_hook.execute(ToolCall(name="browser_open_url"), tmp_path / ".sandbox")

    pinned_config = OpenJarvisConfig(
        repository=config.repository,
        pinned_ref="v0.1.0",
        high_impact_tools=config.high_impact_tools,
        sandbox_dir=config.sandbox_dir,
    )
    assert pinned_config.is_pinned_to_concrete_ref() is True

    hook = OpenJarvisAdapterHook(
        config=pinned_config,
        executor=lambda name, args, sdir: {"ok": True, "tool": name, "args": args, "dir": str(sdir)},
    )
    out = hook.execute(ToolCall(name="browser_open_url", args={"url": "https://example.org"}), tmp_path / ".sandbox")
    assert out["ok"] is True
    assert out["tool"] == "browser_open_url"
