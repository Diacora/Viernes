from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config_loader import ApprovalPolicyConfig, load_identity, load_policies
from src.gate.models import ApprovalChannel, ApprovalStatus
from src.gate.verifier import ApprovalVerifier, hash_code
from src.telemetry.audit_log import AuditLogger


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 12, 19, 18, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: int) -> None:
        self.current += timedelta(seconds=seconds)


def _read_audit_entries(log_path: Path) -> list[dict]:
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _make_verifier(tmp_path: Path) -> tuple[ApprovalVerifier, FakeClock, Path, ApprovalPolicyConfig]:
    policy = load_policies().approval
    log_path = tmp_path / "audit.jsonl"
    clock = FakeClock()
    verifier = ApprovalVerifier(
        policy=policy,
        audit_logger=AuditLogger(log_path=log_path),
        clock=clock,
    )
    return verifier, clock, log_path, policy


def _wrong_code(valid_code: str) -> str:
    return "000000" if valid_code != "000000" else "999999"


def test_approve_valid_dtmf(tmp_path: Path) -> None:
    verifier, _, log_path, _ = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.transfer",
        action_summary="Transferencia simulada",
        scope="finance:demo",
    )

    decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )

    assert decision.approved is True
    assert decision.require_dtmf_fallback is False
    assert challenge.used is True
    assert challenge.attempts == 1
    assert request.status is ApprovalStatus.APPROVED

    entries = _read_audit_entries(log_path)
    assert len(entries) == 1
    assert set(entries[0].keys()) == {
        "timestamp",
        "request_id",
        "action_name",
        "channel",
        "approved",
        "reason",
    }
    assert entries[0]["request_id"] == request.id
    assert entries[0]["action_name"] == "demo.transfer"
    assert entries[0]["channel"] == "dtmf"
    assert entries[0]["approved"] is True
    assert datetime.fromisoformat(entries[0]["timestamp"]).tzinfo == timezone.utc
    assert code not in log_path.read_text(encoding="utf-8")


def test_approve_valid_voice_high_confidence(tmp_path: Path) -> None:
    verifier, _, log_path, policy = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.send_email",
        action_summary="Envío de correo simulado",
        scope="email:send",
    )

    decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.VOICE,
        stt_confidence=policy.min_stt_confidence,
    )

    assert decision.approved is True
    assert decision.require_dtmf_fallback is False
    assert challenge.used is True
    assert challenge.attempts == 1
    assert request.status is ApprovalStatus.APPROVED

    entries = _read_audit_entries(log_path)
    assert len(entries) == 1
    assert entries[0]["channel"] == "voice"
    assert entries[0]["approved"] is True


def test_reject_voice_low_confidence_requires_dtmf_fallback_without_burning(
    tmp_path: Path,
) -> None:
    verifier, _, log_path, policy = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.delete_file",
        action_summary="Borrado simulado",
        scope="files:write",
    )

    low_confidence = max(0.0, policy.min_stt_confidence - 0.15)
    decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.VOICE,
        stt_confidence=low_confidence,
    )

    assert decision.approved is False
    assert decision.require_dtmf_fallback is True
    assert challenge.attempts == 0
    assert challenge.used is False
    assert request.status is ApprovalStatus.PENDING

    fallback_decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )
    assert fallback_decision.approved is True
    assert challenge.used is True
    assert challenge.attempts == 1
    assert request.status is ApprovalStatus.APPROVED

    entries = _read_audit_entries(log_path)
    assert len(entries) == 2
    assert entries[0]["channel"] == "voice"
    assert entries[0]["approved"] is False
    assert entries[0]["reason"] == "low_stt_confidence"
    assert entries[1]["channel"] == "dtmf"
    assert entries[1]["approved"] is True


def test_reject_expired_code(tmp_path: Path) -> None:
    verifier, clock, log_path, policy = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.deploy",
        action_summary="Despliegue simulado",
        scope="ops:deploy",
    )

    clock.advance(policy.ttl_seconds)

    decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )

    assert decision.approved is False
    assert decision.require_dtmf_fallback is False
    assert decision.reason == "challenge_expired"
    assert challenge.used is False
    assert request.status is ApprovalStatus.EXPIRED

    entries = _read_audit_entries(log_path)
    assert len(entries) == 1
    assert entries[0]["approved"] is False
    assert entries[0]["reason"] == "challenge_expired"


def test_reject_after_max_attempts_exhausted(tmp_path: Path) -> None:
    verifier, _, log_path, policy = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.export",
        action_summary="Exportación simulada",
        scope="data:export",
    )
    bad_code = _wrong_code(code)

    for attempt_number in range(1, policy.max_attempts + 1):
        decision = verifier.verify(
            request_id=request.id,
            code=bad_code,
            channel=ApprovalChannel.DTMF,
        )
        assert decision.approved is False
        assert challenge.attempts == attempt_number

    assert request.status is ApprovalStatus.DENIED
    assert challenge.used is False

    final_decision = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )
    assert final_decision.approved is False
    assert final_decision.reason == "max_attempts_exceeded"
    assert request.status is ApprovalStatus.DENIED
    assert challenge.used is False

    entries = _read_audit_entries(log_path)
    assert len(entries) == policy.max_attempts + 1
    assert entries[-1]["reason"] == "max_attempts_exceeded"


def test_reject_reused_code(tmp_path: Path) -> None:
    verifier, _, log_path, _ = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.approve_once",
        action_summary="Aprobación de un solo uso",
        scope="local:demo",
    )

    first = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )
    second = verifier.verify(
        request_id=request.id,
        code=code,
        channel=ApprovalChannel.DTMF,
    )

    assert first.approved is True
    assert challenge.used is True
    assert second.approved is False
    assert second.reason == "challenge_already_used"
    assert request.status is ApprovalStatus.APPROVED

    entries = _read_audit_entries(log_path)
    assert len(entries) == 2
    assert entries[0]["approved"] is True
    assert entries[1]["approved"] is False
    assert entries[1]["reason"] == "challenge_already_used"


def test_challenge_stores_only_sha256_hash(tmp_path: Path) -> None:
    verifier, _, _, _ = _make_verifier(tmp_path)
    request, challenge, code = verifier.create_challenge(
        action_name="demo.hash_check",
        action_summary="Verificación de almacenamiento seguro",
        scope="security:check",
    )

    assert re.fullmatch(r"[0-9a-f]{64}", challenge.code_hash) is not None
    assert challenge.code_hash == hash_code(request.id, code)
    assert code not in challenge.model_dump_json()


def test_identity_and_policy_load_from_config() -> None:
    identity = load_identity()
    policies = load_policies()

    assert identity.name
    assert identity.aliases
    assert identity.locale
    assert policies.approval.ttl_seconds == 180
    assert policies.approval.max_attempts == 2
    assert policies.approval.min_stt_confidence == 0.85
    assert policies.approval.require_dtmf_fallback_on_low_confidence is True
