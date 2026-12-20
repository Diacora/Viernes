from __future__ import annotations

import json
import os
from typing import Any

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
from src.memory.store import MemoryStore
from src.telemetry.audit_log import AuditLogger


def parse_cli_input(raw_text: str) -> tuple[str, str]:
    """Classify interactive CLI input into exit, reset, deep, done, del, forget, or chat."""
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
    if lowered == "/done":
        return "done_empty", ""
    if lowered.startswith("/done "):
        return "done", stripped[6:].strip()
    if lowered == "/del":
        return "delete_empty", ""
    if lowered.startswith("/del "):
        return "delete", stripped[5:].strip()
    if lowered == "/forget":
        return "forget_empty", ""
    if lowered.startswith("/forget "):
        return "forget", stripped[8:].strip()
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


def format_startup_reminders(reminders: list[dict[str, Any]]) -> str:
    """Format a concise startup alert when reminders are due or scheduled for today."""
    if not reminders:
        return ""
    lines = [f"[RECORDATORIOS VENCIDOS O PARA HOY ({len(reminders)})]"]
    for rem in reminders:
        rec_tag = f" [{rem['recurrence']}]" if rem.get("recurrence") else ""
        lines.append(f"  - #{rem['id']}: {rem['title']} (vence UTC: {rem['due_at_utc']}){rec_tag}")
    lines.append("  Usa '/done <id>' para completarlo o '/del <id>' para eliminarlo.")
    return "\n".join(lines)


def _parse_positive_int(raw_value: str) -> int | None:
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        return None
    return parsed if parsed > 0 else None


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

    browser_path = os.getenv("BROWSER_PATH", "").strip() or None
    browser_profile = os.getenv("BROWSER_PROFILE", "").strip() or None

    memory_store = MemoryStore()
    audit_logger = AuditLogger()
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)
    local_engine = LocalDesktopEngine(
        memory_store=memory_store,
        browser_executable=browser_path,
        browser_profile=browser_profile,
    )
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
        memory_store=memory_store,
    )

    browser_label = (
        f"{browser_path} (perfil: {browser_profile or 'predeterminado'})"
        if browser_path
        else "predeterminado del sistema"
    )
    print(f"=== {identity.name} ({identity.locale}) — Chat Local Sprint 4 ===")
    print(f"Alias          : {', '.join(identity.aliases)}")
    print(f"Modelo normal  : {agent.model}")
    print(f"Modelo /deep   : {agent.deep_model}")
    print(f"Navegador      : {browser_label}")
    print(f"Memoria SQLite : {memory_store.db_path}")
    print(f"Sandbox dir    : {runner.sandbox_dir}")
    print(
        "Comandos       : /deep <mensaje> | /done <id> | /del <id> | "
        "/forget <id> | /reset | /exit"
    )

    due_today = memory_store.list_due_or_today_reminders()
    alert = format_startup_reminders(due_today)
    if alert:
        print()
        print(alert)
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
        if command == "done_empty":
            print("Uso: /done <id>")
            continue
        if command == "done":
            reminder_id = _parse_positive_int(payload)
            if reminder_id is None:
                print("ID inválido. Uso: /done <id numérico positivo>")
                continue
            if memory_store.mark_reminder_done(reminder_id):
                print(f"Recordatorio #{reminder_id} marcado como completado.")
            else:
                print(f"No se encontró un recordatorio pendiente con ID #{reminder_id}.")
            continue
        if command == "delete_empty":
            print("Uso: /del <id>")
            continue
        if command == "delete":
            reminder_id = _parse_positive_int(payload)
            if reminder_id is None:
                print("ID inválido. Uso: /del <id numérico positivo>")
                continue
            if memory_store.delete_reminder(reminder_id):
                print(f"Recordatorio #{reminder_id} eliminado permanentemente.")
            else:
                print(f"No se encontró un recordatorio con ID #{reminder_id}.")
            continue
        if command == "forget_empty":
            print("Uso: /forget <id>")
            continue
        if command == "forget":
            memory_id = _parse_positive_int(payload)
            if memory_id is None:
                print("ID inválido. Uso: /forget <id numérico positivo>")
                continue
            if memory_store.forget(memory_id):
                print(f"Recuerdo #{memory_id} eliminado de la memoria local.")
            else:
                print(f"No se encontró un recuerdo con ID #{memory_id}.")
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
