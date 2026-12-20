from __future__ import annotations

from src.config_loader import load_identity, load_policies
from src.gate.models import ApprovalChannel, ApprovalStatus
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger


def _prompt_with_default(label: str, default: str) -> str:
    raw = input(f"{label} [{default}]: ").strip()
    return raw if raw else default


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


def run_cli() -> None:
    identity = load_identity()
    policies = load_policies()
    audit_logger = AuditLogger()
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)

    allowed = ", ".join(channel.value for channel in policies.approval.channels_allowed)
    print(f"=== {identity.name} ({identity.locale}) ===")
    print(f"Alias configurados: {', '.join(identity.aliases)}")
    print(
        "Política activa: "
        f"TTL={policies.approval.ttl_seconds}s | "
        f"max_attempts={policies.approval.max_attempts} | "
        f"canales={allowed} | "
        f"min_stt_confidence={policies.approval.min_stt_confidence}"
    )
    print()

    action_name = _prompt_with_default("Acción de prueba", "demo.sensitive_action")
    action_summary = _prompt_with_default(
        "Resumen de la acción",
        "Ejecutar operación simulada protegida por aprobación humana",
    )
    scope = _prompt_with_default("Alcance (scope)", "local:demo")

    request, challenge, simulated_code = verifier.create_challenge(
        action_name=action_name,
        action_summary=action_summary,
        scope=scope,
    )

    print()
    print(f"Solicitud creada por {identity.name}:")
    print(f"  request_id : {request.id}")
    print(f"  acción     : {request.action_name} ({request.scope})")
    print(f"  resumen    : {request.action_summary}")
    print(f"  expira UTC : {request.expires_at.isoformat()}")
    print(f"  estado     : {request.status.value}")
    print(f"  [SIMULACIÓN LOCAL] Código temporal: {simulated_code}")
    print(f"  hash SHA-256 guardado: {challenge.code_hash}")
    print()

    while request.status is ApprovalStatus.PENDING:
        raw_channel = input(f"Canal ({allowed}) o 'q' para salir: ").strip().lower()
        if raw_channel == "q":
            print("Sesión cancelada por el usuario.")
            break

        stt_confidence: float | None = None
        if raw_channel == ApprovalChannel.VOICE.value:
            stt_confidence = _prompt_confidence()

        code = input("Ingresa el código de aprobación: ").strip()
        decision = verifier.verify(
            request_id=request.id,
            code=code,
            channel=raw_channel,
            stt_confidence=stt_confidence,
        )

        print(
            f"Decisión -> approved={decision.approved} | "
            f"reason={decision.reason} | "
            f"require_dtmf_fallback={decision.require_dtmf_fallback}"
        )
        print(
            f"Estado={request.status.value} | "
            f"Intentos consumidos={challenge.attempts}/{policies.approval.max_attempts}"
        )
        if decision.require_dtmf_fallback:
            print(
                f"{identity.name}: confianza de voz insuficiente; "
                "no se quemó el reto. Reintenta por canal 'dtmf'."
            )
        print()

    if request.status is ApprovalStatus.APPROVED:
        replay_check = input(
            "¿Probar reutilizar el mismo código para validar el bloqueo? [s/N]: "
        ).strip().lower()
        if replay_check in {"s", "si", "sí", "y", "yes"}:
            replay_decision = verifier.verify(
                request_id=request.id,
                code=simulated_code,
                channel=ApprovalChannel.DTMF,
            )
            print(
                f"Reintento -> approved={replay_decision.approved} | "
                f"reason={replay_decision.reason} | "
                f"require_dtmf_fallback={replay_decision.require_dtmf_fallback}"
            )

    print(f"Ruta de auditoría: {audit_logger.log_path}")


def main() -> None:
    try:
        run_cli()
    except (KeyboardInterrupt, EOFError):
        print("\nEjecución interrumpida.")


if __name__ == "__main__":
    main()
