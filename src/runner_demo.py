from __future__ import annotations

import json
from pathlib import Path

from src.adapters.openjarvis_runner import (
    ToolCall,
    ViernesRunner,
    load_openjarvis_config,
)
from src.config_loader import load_identity, load_policies
from src.gate.models import ApprovalChannel, ApprovalRequest, ApprovalStatus
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger

REQUIRED_AUDIT_KEYS = frozenset(
    {"timestamp", "request_id", "action_name", "channel", "approved", "reason"}
)


def _prompt_confidence() -> float | None:
    while True:
        raw = input("Confianza STT simulada (0.0 a 1.0, Enter para omitir): ").strip()
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            print("Ingresa un número válido entre 0.0 y 1.0.")
            continue
        if 0.0 <= value <= 1.0:
            return value
        print("El valor debe estar entre 0.0 y 1.0.")


def _verify_audit_log(
    log_path: Path,
    session_request_ids: set[str],
    delivered_codes: list[str],
) -> tuple[bool, int, list[dict]]:
    if not log_path.is_file():
        return False, 0, []

    raw_text = log_path.read_text(encoding="utf-8")
    for secret_code in delivered_codes:
        if secret_code in raw_text:
            raise AssertionError("Security violation: plaintext code found in audit log.")

    total_lines = 0
    session_entries: list[dict] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict) or not REQUIRED_AUDIT_KEYS.issubset(parsed.keys()):
            return False, total_lines, session_entries
        total_lines += 1
        if parsed.get("request_id") in session_request_ids:
            session_entries.append(parsed)

    return total_lines > 0, total_lines, session_entries


def run_demo() -> None:
    identity = load_identity()
    policies = load_policies()
    oj_config = load_openjarvis_config()

    audit_logger = AuditLogger()
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)

    delivered_codes: list[str] = []

    def out_of_band_notifier(request: ApprovalRequest, plain_code: str) -> None:
        delivered_codes.append(plain_code)
        print()
        print("[NOTIFICADOR FUERA DE BANDA -> USUARIO]")
        print(f"  request_id : {request.id}")
        print(f"  acción     : {request.action_name} ({request.scope})")
        print(f"  expira UTC : {request.expires_at.isoformat()}")
        print(
            f"  código OTP : {plain_code}  "
            "(entregado fuera de banda; nunca devuelto en ExecutionResult)"
        )
        print()

    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_config,
        challenge_notifier=out_of_band_notifier,
    )

    allowed_channels = ", ".join(ch.value for ch in policies.approval.channels_allowed)
    print(f"=== {identity.name} ({identity.locale}) — Demo Runner Sprint 2 ===")
    print(f"Alias          : {', '.join(identity.aliases)}")
    print(f"OpenJarvis ref : {oj_config.pinned_ref}")
    print(f"Sandbox dir    : {runner.sandbox_dir}")
    print(
        f"Política gate  : TTL={policies.approval.ttl_seconds}s | "
        f"max_attempts={policies.approval.max_attempts} | "
        f"canales={allowed_channels} | "
        f"min_stt_confidence={policies.approval.min_stt_confidence}"
    )
    print()

    session_request_ids: set[str] = set()

    # (a) Acción segura de bajo impacto (no requiere reto)
    print("--- (a) Acción segura de bajo impacto ---")
    safe_call = ToolCall(
        name="browser_open_url",
        args={"url": "https://example.org"},
        is_high_impact=False,
    )
    safe_result = runner.submit(safe_call)
    if safe_result.request_id:
        session_request_ids.add(safe_result.request_id)
    print(
        f"Herramienta={safe_result.action_name} | "
        f"status={safe_result.status} | executed={safe_result.executed}"
    )
    print(f"Salida: {safe_result.output}")
    print()

    # (b) Acción crítica bloqueada hasta aprobación humana
    print("--- (b) Acción crítica de alto impacto (simulada, no destructiva) ---")
    critical_call = ToolCall(
        name="gmail_send",
        args={
            "to": "demo@example.com",
            "subject": "Prueba no destructiva de aprobación",
        },
        is_high_impact=True,
    )
    pending_result = runner.submit(critical_call)
    assert pending_result.request is not None and pending_result.request_id is not None
    session_request_ids.add(pending_result.request_id)

    print(
        f"Resultado para el agente -> status={pending_result.status} | "
        f"executed={pending_result.executed} | "
        f"request_id={pending_result.request_id}"
    )
    print(
        f"{identity.name}: acción '{critical_call.name}' bloqueada hasta recibir aprobación válida."
    )
    print()

    current_result = pending_result
    while not current_result.executed and pending_result.request.status is ApprovalStatus.PENDING:
        raw_channel = input(f"Canal ({allowed_channels}) o 'q' para cancelar: ").strip().lower()
        if raw_channel == "q":
            print("Aprobación cancelada por el usuario; la acción crítica NO fue ejecutada.")
            break

        stt_confidence: float | None = None
        if raw_channel == ApprovalChannel.VOICE.value:
            stt_confidence = _prompt_confidence()

        entered_code = input("Ingresa el código OTP recibido fuera de banda: ").strip()
        current_result = runner.verify_attempt(
            request_id=pending_result.request_id,
            code=entered_code,
            channel=raw_channel,
            stt_confidence=stt_confidence,
        )

        decision = current_result.decision
        assert decision is not None
        print(
            f"Decisión -> approved={decision.approved} | "
            f"reason={decision.reason} | "
            f"require_dtmf_fallback={decision.require_dtmf_fallback}"
        )
        print(
            f"Estado runner -> status={current_result.status} | "
            f"executed={current_result.executed}"
        )
        if decision.require_dtmf_fallback:
            print(
                f"{identity.name}: confianza de voz baja; el reto no se quemó. "
                "Reintenta usando canal 'dtmf'."
            )
        if current_result.executed:
            print(f"Salida simulada tras aprobación: {current_result.output}")
        print()

    if not current_result.executed:
        print(f"Confirmación: '{critical_call.name}' permaneció bloqueada (executed=False).")
        print()

    # (c) Verificación de logs/audit.jsonl
    print("--- (c) Verificación de logs/audit.jsonl ---")
    is_valid, total_entries, session_entries = _verify_audit_log(
        audit_logger.log_path,
        session_request_ids,
        delivered_codes,
    )
    print(f"Archivo            : {audit_logger.log_path}")
    print(f"JSONL válido       : {is_valid}")
    print(f"Entradas totales   : {total_entries}")
    print(f"Entradas de sesión : {len(session_entries)}")
    for entry in session_entries:
        print(f"  - {json.dumps(entry, ensure_ascii=False)}")


def main() -> None:
    try:
        run_demo()
    except (KeyboardInterrupt, EOFError):
        print("\nEjecución interrumpida.")


if __name__ == "__main__":
    main()
