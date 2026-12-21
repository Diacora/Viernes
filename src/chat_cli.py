from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.adapters.composite_engine import LOCAL_DESKTOP_TOOLS, CompositeEngine
from src.adapters.google_workspace_engine import (
    DEFAULT_CREDENTIALS_PATH,
    DEFAULT_TOKEN_PATH,
    GoogleWorkspaceEngine,
    WorkspaceError,
)
from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import (
    OpenJarvisEngine,
    ToolCall,
    ViernesRunner,
    load_openjarvis_config,
)
from src.brain.gemini_agent import ViernesAgent
from src.config_loader import load_identity, load_policies
from src.core.brief import (
    ALLOWED_BRIEF_READ_TOOLS,
    BRIEF_SYNTHESIS_MODEL,
    BriefEngine,
    BriefReport,
    format_brief_terminal,
)
from src.gate.models import ApprovalChannel, ApprovalRequest, Decision
from src.gate.verifier import ApprovalVerifier
from src.memory.store import MemoryStore
from src.telemetry.audit_log import AuditLogger


def parse_cli_input(raw_text: str) -> tuple[str, str]:
    """Classify interactive CLI input into exit, reset, brief, deep, done, del, forget, or chat."""
    stripped = raw_text.strip()
    lowered = stripped.lower()

    if lowered in {"/exit", "/quit", "salir"}:
        return "exit", ""
    if lowered == "/reset":
        return "reset", ""
    if lowered == "/brief" or lowered.startswith("/brief "):
        return "brief", stripped[6:].strip()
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


def execute_brief_command(
    brief_engine: BriefEngine,
    agent: ViernesAgent,
    *,
    assistant_name: str,
) -> tuple[BriefReport, str]:
    """Run read-only /brief, mark the session tainted until /reset, and format output."""
    report = brief_engine.generate_brief()
    agent.register_brief_report(report)
    rendered = format_brief_terminal(report, assistant_name=assistant_name)
    return report, rendered


def parse_local_confirm_answer(raw_text: str) -> bool:
    """Approve local [s/N] confirmation ONLY when the user explicitly enters 's'."""
    return raw_text.strip().lower() == "s"


def format_approval_banner(
    tool_call: ToolCall,
    request: ApprovalRequest | None = None,
    *,
    reason: str | None = None,
) -> str:
    """Format exact tool name and full raw arguments for OTP or local [s/N] confirmation."""
    raw_args_json = json.dumps(tool_call.args, ensure_ascii=False, indent=2)
    header = (
        "[SOLICITUD DE APROBACIÓN — ACCIÓN DE ALTO IMPACTO]"
        if request is not None
        else "[CONFIRMACIÓN RÁPIDA LOCAL — REVISAR ANTES DE EJECUTAR]"
    )
    lines = [
        "",
        header,
        f"  Herramienta : {tool_call.name}",
    ]
    if reason:
        lines.append(f"  Motivo      : {reason}")
    if tool_call.name == "shell_exec" and "command" in tool_call.args:
        lines.append(f"  Comando     : {tool_call.args['command']}")
    elif tool_call.name == "gmail_send":
        lines.append(f"  Para (to)   : {tool_call.args.get('to', '')}")
        lines.append(f"  Asunto      : {tool_call.args.get('subject', '')}")
        lines.append("  Cuerpo      :")
        lines.append(str(tool_call.args.get("body", "")))
    elif tool_call.name == "gmail_delete":
        lines.append(f"  message_id  : {tool_call.args.get('message_id', '')}")
        lines.append("  Efecto      : moverá el mensaje a la papelera (NO borrado permanente)")
    elif tool_call.name == "calendar_write":
        lines.append(f"  Título      : {tool_call.args.get('summary', '')}")
        lines.append(f"  Inicio      : {tool_call.args.get('start_iso', '')}")
        lines.append(f"  Fin         : {tool_call.args.get('end_iso', '')}")
        attendees = tool_call.args.get("attendees")
        lines.append(
            f"  Invitados   : {', '.join(attendees) if isinstance(attendees, list) and attendees else '(ninguno)'}"
        )
        lines.append(f"  Descripción : {tool_call.args.get('description', '')}")
    elif tool_call.name == "browser_open_url":
        lines.append("  Nota        : sesión con datos externos (anti-exfiltración por URL)")
        lines.append(f"  URL         : {tool_call.args.get('url', '')}")
    elif tool_call.name == "memory_save":
        lines.append("  Nota        : sesión con datos externos (anti-envenenamiento de memoria)")
        lines.append(f"  Categoría   : {tool_call.args.get('category', 'general')}")
        lines.append(f"  Contenido   : {tool_call.args.get('content', '')}")
    elif tool_call.name in {"reminder_create", "reminder_update", "reminder_delete", "reminder_done"}:
        lines.append("  Nota        : sesión con datos externos (protección de recordatorios locales)")

    lines.extend(["  Argumentos crudos:", raw_args_json])
    if request is not None:
        lines.extend(
            [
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


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


def _resolve_project_path(raw_value: str | None, default_path: Path) -> Path:
    if raw_value is None or not raw_value.strip():
        return default_path
    candidate = Path(raw_value.strip())
    if candidate.is_absolute():
        return candidate
    return (default_path.parent.parent / candidate).resolve()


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
    workspace_enabled = _env_flag("WORKSPACE_ENABLED", default=False)
    workspace_read_only = _env_flag("WORKSPACE_READ_ONLY", default=True)
    google_creds_path = _resolve_project_path(
        os.getenv("GOOGLE_CREDENTIALS_PATH"),
        DEFAULT_CREDENTIALS_PATH,
    )
    google_token_path = _resolve_project_path(
        os.getenv("GOOGLE_TOKEN_PATH"),
        DEFAULT_TOKEN_PATH,
    )

    memory_store = MemoryStore()
    audit_logger = AuditLogger()
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)
    local_engine = LocalDesktopEngine(
        memory_store=memory_store,
        browser_executable=browser_path,
        browser_profile=browser_profile,
    )

    active_engine: OpenJarvisEngine = local_engine
    include_workspace_tools = False
    workspace_status = "desactivado (WORKSPACE_ENABLED=false)"

    if workspace_enabled:
        if google_creds_path.is_file():
            workspace_engine = GoogleWorkspaceEngine(
                credentials_path=google_creds_path,
                token_path=google_token_path,
                read_only=workspace_read_only,
            )
            active_engine = CompositeEngine.from_registrations(
                [
                    (LOCAL_DESKTOP_TOOLS, local_engine),
                    (GoogleWorkspaceEngine.SUPPORTED_TOOLS, workspace_engine),
                ]
            )
            include_workspace_tools = True
            mode_label = (
                "solo lectura"
                if workspace_read_only
                else "lectura/escritura (confirmación local [s/N])"
            )
            workspace_status = f"activo ({mode_label}; credenciales: {google_creds_path.name})"
        else:
            workspace_status = (
                f"degradado a solo local (no se encontró {google_creds_path}; "
                "descarga tu client_secret_*.json en secrets/)"
            )
            print(
                f"Aviso: WORKSPACE_ENABLED=true pero no existe '{google_creds_path}'. "
                "Continuando únicamente con herramientas locales."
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

    def interactive_local_confirm_callback(tool_call: ToolCall, reason: str) -> bool:
        print(format_approval_banner(tool_call, reason=reason))
        print()
        answer = input("¿Confirmar ejecución? [s/N]: ")
        approved = parse_local_confirm_answer(answer)
        if not approved:
            print("Acción cancelada por el usuario.")
        return approved

    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_config,
        engine=active_engine,
        challenge_notifier=out_of_band_notifier,
    )
    agent = ViernesAgent(
        identity=identity,
        runner=runner,
        approval_callback=interactive_approval_callback,
        local_confirm_callback=interactive_local_confirm_callback,
        memory_store=memory_store,
        include_workspace_tools=include_workspace_tools,
    )

    brief_read_executor = None
    if include_workspace_tools:

        def _brief_read_via_runner(call: ToolCall) -> dict[str, Any]:
            if call.name not in ALLOWED_BRIEF_READ_TOOLS:
                raise PermissionError(f"/brief solo permite lecturas; bloqueada '{call.name}'.")
            res = runner.submit(call)
            if not res.executed or res.output is None:
                raise WorkspaceError(f"Lectura '{call.name}' no ejecutada ({res.status}).")
            return res.output

        brief_read_executor = _brief_read_via_runner

    brief_engine = BriefEngine(
        memory_store=memory_store,
        read_executor=brief_read_executor,
        llm_client=agent.client,
        synthesis_model=BRIEF_SYNTHESIS_MODEL,
    )

    browser_label = (
        f"{browser_path} (perfil: {browser_profile or 'predeterminado'})"
        if browser_path
        else "predeterminado del sistema"
    )
    print(f"=== {identity.name} ({identity.locale}) — Chat Local Sprint 5B ===")
    print(f"Alias          : {', '.join(identity.aliases)}")
    print(f"Modelo normal  : {agent.model}")
    print(f"Modelo /deep   : {agent.deep_model}")
    print(f"Navegador      : {browser_label}")
    print(f"Workspace      : {workspace_status}")
    print(f"Rúbrica /brief : {brief_engine.config_source} (tz: {brief_engine.config.timezone})")
    print(f"Memoria SQLite : {memory_store.db_path}")
    print(f"Sandbox dir    : {runner.sandbox_dir}")
    print(
        "Comandos       : /brief | /deep <mensaje> | /done <id> | /del <id> | "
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
        if command == "brief":
            try:
                _, rendered_brief = execute_brief_command(
                    brief_engine,
                    agent,
                    assistant_name=identity.name,
                )
                print(rendered_brief)
                print()
            except Exception as exc:
                print(f"Error al generar /brief: {exc}")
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
