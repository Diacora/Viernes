from __future__ import annotations

import json
import os

from dotenv import load_dotenv

from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import (
    ToolCall,
    ViernesRunner,
    load_openjarvis_config,
)
from src.brain.gemini_agent import ViernesAgent
from src.config_loader import load_identity, load_policies
from src.gate.models import ApprovalChannel, ApprovalRequest, Decision
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger


def parse_cli_input(raw_text: str) -> tuple[str, str]:
    """Classify interactive CLI input into exit, reset, deep, or normal chat commands."""
    stripped = raw_text.strip()
    lowered = stripped.lower()

    if lowered in {"/exit", "/quit", "salir"}:
        return "exit", ""
    if lowered == "/reset":
        return "reset", ""
    if lowered == "/deep":
        return "deep_empty", ""
    if lowered.startswith("/deep "):
        return "deep", stripped[6:].strip()
    return "chat", stripped


def format_approval_banner(tool_call: ToolCall, request: ApprovalRequest) -> str:
    """Format exact tool name and full raw arguments before requesting an OTP."""
    raw_args_json = json.dumps(tool_call.args, ensure_ascii=False, indent=2)
    lines = [
        "",
        "[SOLICITUD DE APROBACIÓN — ACCIÓN DE ALTO IMPACTO]",
        f"  Herramienta : {tool_call.name}",
    ]
    if tool_call.name == "shell_exec" and "command" in tool_call.args:
        lines.append(f"  Comando     : {tool_call.args['command']}")
    lines.extend(
        [
            "  Argumentos crudos:",
            raw_args_json,
            f"  request_id  : {request.id}",
            f"  Expira UTC  : {request.expires_at.isoformat()}",
        ]
    )
    return "\n".join(lines)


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


def run_chat_cli() -> None:
    load_dotenv()

    identity = load_identity()
    policies = load_policies()
    oj_config = load_openjarvis_config()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "tu_api_key_aqui":
        print(
            "Error: falta configurar GEMINI_API_KEY. "
            "Copia .env.example a .env y coloca tu clave real."
        )
        return

    audit_logger = AuditLogger()
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)
    local_engine = LocalDesktopEngine()
    allowed_channels = ", ".join(ch.value for ch in policies.approval.channels_allowed)

    def out_of_band_notifier(request: ApprovalRequest, plain_code: str) -> None:
        print()
        print("[NOTIFICADOR FUERA DE BANDA -> USUARIO]")
        print(f"  request_id : {request.id}")
        print(f"  acción     : {request.action_name}")
        print(f"  expira UTC : {request.expires_at.isoformat()}")
        print(
            f"  código OTP : {plain_code}  "
            "(entregado fuera de banda; nunca enviado a Gemini)"
        )

    def interactive_approval_callback(
        tool_call: ToolCall,
        request: ApprovalRequest,
        last_decision: Decision | None,
    ) -> tuple[ApprovalChannel | str, str, float | None] | None:
        print(format_approval_banner(tool_call, request))
        if last_decision is not None:
            print(
                f"  Último intento -> reason={last_decision.reason} | "
                f"require_dtmf_fallback={last_decision.require_dtmf_fallback}"
            )
            if last_decision.require_dtmf_fallback:
                print(
                    f"  {identity.name}: confianza de voz baja; el reto no se quemó. "
                    "Reintenta usando canal 'dtmf'."
                )
        print()

        raw_channel = input(f"Canal ({allowed_channels}) o 'q' para cancelar: ").strip().lower()
        if raw_channel == "q":
            print("Acción cancelada por el usuario.")
            return None

        stt_confidence: float | None = None
        if raw_channel == ApprovalChannel.VOICE.value:
            stt_confidence = _prompt_confidence()

        entered_code = input("Ingresa el código OTP recibido fuera de banda: ").strip()
        return raw_channel, entered_code, stt_confidence

    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_config,
        engine=local_engine,
        challenge_notifier=out_of_band_notifier,
    )
    agent = ViernesAgent(
        identity=identity,
        runner=runner,
        approval_callback=interactive_approval_callback,
    )

    print(f"=== {identity.name} ({identity.locale}) — Chat Local Sprint 3 ===")
    print(f"Alias          : {', '.join(identity.aliases)}")
    print(f"Modelo normal  : {agent.model}")
    print(f"Modelo /deep   : {agent.deep_model}")
    print(f"Sandbox dir    : {runner.sandbox_dir}")
    print("Comandos       : /deep <mensaje> | /reset | /exit")
    print()

    while True:
        raw_input = input("Tú> ")
        command, payload = parse_cli_input(raw_input)

        if command == "exit":
            print(f"{identity.name}: Hasta luego.")
            break
        if command == "reset":
            agent.reset_conversation()
            print("Contexto de conversación reiniciado.")
            continue
        if command == "deep_empty":
            print("Uso: /deep <mensaje>")
            continue
        if not payload:
            continue

        use_deep = command == "deep"
        if use_deep:
            print(f"[modo profundo: {agent.deep_model}]")

        try:
            reply = agent.send_message(payload, use_deep=use_deep)
        except Exception as exc:
            print(f"Error al consultar Gemini: {exc}")
            continue

        print(f"{identity.name}> {reply}")
        print()


def main() -> None:
    try:
        run_chat_cli()
    except (KeyboardInterrupt, EOFError):
        print("\nSesión finalizada.")


if __name__ == "__main__":
    main()
