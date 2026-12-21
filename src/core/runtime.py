from __future__ import annotations

import inspect
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from src.adapters.composite_engine import LOCAL_DESKTOP_TOOLS, CompositeEngine
from src.adapters.google_workspace_engine import (
    DEFAULT_CREDENTIALS_PATH,
    DEFAULT_TOKEN_PATH,
    GoogleWorkspaceEngine,
    WorkspaceError,
)
from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import (
    ChallengeNotifier,
    OpenJarvisEngine,
    ToolCall,
    ViernesRunner,
    load_openjarvis_config,
)
from src.brain.gemini_agent import ViernesAgent
from src.chat_cli import format_approval_banner
from src.config_loader import IdentityConfig, load_identity, load_policies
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
from src.voice.interfaces import ZERO_AUDIO_LEVEL, AudioLevelFrame


VOICE_EAR_MODE_INSTRUCTION = (
    "Modo oído (solo para este turno por voz): responde de forma breve, natural y "
    "conversacional en 1 a 3 frases, sin Markdown, sin asteriscos ni listas largas; "
    "si el tema requiere detalle extenso, da un resumen hablado claro e indica que "
    "el detalle completo queda en pantalla."
)


class RuntimeState(str, Enum):
    """Lifecycle states exposed to any UI frontend (PySide6, future web/Tauri, CLI)."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    AWAITING_CONFIRM = "awaiting_confirm"
    AWAITING_OTP = "awaiting_otp"
    ERROR = "error"


class RuntimeEventType(str, Enum):
    """Typed thread-safe events emitted by AssistantRuntime."""

    STATE_CHANGED = "state_changed"
    ASSISTANT_MESSAGE = "assistant_message"
    BRIEF_READY = "brief_ready"
    TAINT_CHANGED = "taint_changed"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    AUDIO_LEVEL = "audio_level"
    TRANSCRIPT = "transcript"
    VOICE_ERROR = "voice_error"
    NOTICE = "notice"
    ERROR = "error"


class ApprovalPrompt(BaseModel):
    """UI-safe approval prompt metadata.

    Security invariant: NEVER contains plaintext OTP codes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: Literal[2, 3]
    request_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    raw_fields: dict[str, str] = Field(default_factory=dict)
    raw_banner: str = ""
    reason: str | None = None
    expires_at: str | None = None
    last_decision_reason: str | None = None
    require_dtmf_fallback: bool = False


class RuntimeEvent(BaseModel):
    """Immutable event dispatched from the serial runtime worker to UI subscribers.

    Security invariant: NEVER contains plaintext OTP codes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_type: RuntimeEventType
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    state: RuntimeState
    tainted: bool = False
    text: str | None = None
    brief_report: BriefReport | None = None
    approval_prompt: ApprovalPrompt | None = None
    audio_level: AudioLevelFrame | None = None
    request_id: str | None = None
    approved: bool | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


RuntimeEventListener = Callable[[RuntimeEvent], None]


@dataclass
class _WorkItem:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class _PendingConfirm:
    request_id: str
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    cancelled: bool = False


@dataclass
class _PendingOtp:
    request_id: str
    event: threading.Event = field(default_factory=threading.Event)
    code: str | None = None
    channel: ApprovalChannel | str = ApprovalChannel.DTMF
    stt_confidence: float | None = None
    cancelled: bool = False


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


def default_out_of_band_notifier(request: ApprovalRequest, plain_code: str) -> None:
    """Deliver Level 3 OTP out-of-band to stderr (never into UI events or LLM context)."""
    lines = [
        "",
        "[NOTIFICADOR FUERA DE BANDA -> USUARIO]",
        f"  request_id : {request.id}",
        f"  acción     : {request.action_name}",
        f"  expira UTC : {request.expires_at.isoformat()}",
        f"  código OTP : {plain_code}  (entregado fuera de banda; nunca mostrado en la tarjeta UI)",
        "",
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)


def build_approval_raw_fields(
    tool_call: ToolCall,
    *,
    reason: str | None = None,
    request: ApprovalRequest | None = None,
) -> dict[str, str]:
    """Extract full, unedited plain-text fields for human inspection before execution."""
    fields: dict[str, str] = {"Herramienta": tool_call.name}
    if reason:
        fields["Motivo"] = reason

    if tool_call.name == "shell_exec" and "command" in tool_call.args:
        fields["Comando"] = str(tool_call.args["command"])
    elif tool_call.name == "gmail_send":
        fields["Para"] = str(tool_call.args.get("to", ""))
        fields["Asunto"] = str(tool_call.args.get("subject", ""))
        fields["Cuerpo"] = str(tool_call.args.get("body", ""))
    elif tool_call.name == "gmail_delete":
        fields["message_id"] = str(tool_call.args.get("message_id", ""))
        fields["Efecto"] = "Moverá el mensaje a la papelera (NO borrado permanente)"
    elif tool_call.name == "calendar_write":
        fields["Título"] = str(tool_call.args.get("summary", ""))
        fields["Inicio"] = str(tool_call.args.get("start_iso", ""))
        fields["Fin"] = str(tool_call.args.get("end_iso", ""))
        attendees = tool_call.args.get("attendees")
        fields["Invitados"] = (
            ", ".join(str(item) for item in attendees)
            if isinstance(attendees, list) and attendees
            else "(ninguno)"
        )
        fields["Descripción"] = str(tool_call.args.get("description", ""))
    elif tool_call.name == "browser_open_url":
        fields["Nota"] = "Sesión con datos externos (anti-exfiltración por URL)"
        fields["URL"] = str(tool_call.args.get("url", ""))
    elif tool_call.name == "memory_save":
        fields["Nota"] = "Sesión con datos externos (anti-envenenamiento de memoria)"
        fields["Categoría"] = str(tool_call.args.get("category", "general"))
        fields["Contenido"] = str(tool_call.args.get("content", ""))
    elif tool_call.name in {
        "reminder_create",
        "reminder_update",
        "reminder_delete",
        "reminder_done",
    }:
        fields["Nota"] = "Sesión con datos externos (protección de recordatorios locales)"

    fields["Argumentos crudos"] = json.dumps(tool_call.args, ensure_ascii=False, indent=2)
    if request is not None:
        fields["request_id"] = request.id
        fields["Expira UTC"] = request.expires_at.isoformat()
    return fields


def build_approval_prompt(
    tool_call: ToolCall,
    *,
    level: Literal[2, 3],
    request_id: str,
    reason: str | None = None,
    request: ApprovalRequest | None = None,
    last_decision: Decision | None = None,
) -> ApprovalPrompt:
    """Build an immutable plain-text ApprovalPrompt with zero OTP secrets."""
    if level == 3:
        summary = f"Autorización OTP requerida para '{tool_call.name}'."
    else:
        summary = f"Confirmación local requerida para '{tool_call.name}'."

    return ApprovalPrompt(
        level=level,
        request_id=request_id,
        tool_name=tool_call.name,
        summary=summary,
        raw_fields=build_approval_raw_fields(tool_call, reason=reason, request=request),
        raw_banner=format_approval_banner(tool_call, request=request, reason=reason),
        reason=reason,
        expires_at=request.expires_at.isoformat() if request is not None else None,
        last_decision_reason=last_decision.reason if last_decision is not None else None,
        require_dtmf_fallback=(
            bool(last_decision.require_dtmf_fallback) if last_decision is not None else False
        ),
    )


class AssistantRuntime:
    """In-process serial runtime controller decoupling the agent brain from any UI.

    - Executes one operation at a time on a dedicated worker thread (no HTTP server).
    - Rejects concurrent operations cleanly with a busy notice instead of racing history/taint.
    - Bridges Nivel 2 (`local_confirm_callback`) and Nivel 3 (`approval_callback` OTP) via
      fail-closed `threading.Event` waits that unblock cleanly on cancel, timeout, or shutdown.
    """

    def __init__(
        self,
        *,
        identity: IdentityConfig,
        agent: ViernesAgent,
        brief_engine: BriefEngine | None = None,
        memory_store: MemoryStore | None = None,
        on_event: RuntimeEventListener | None = None,
        confirm_timeout_seconds: float = 180.0,
        otp_timeout_seconds: float = 180.0,
        startup_warnings: list[str] | None = None,
        workspace_status: str = "",
    ) -> None:
        if confirm_timeout_seconds <= 0:
            raise ValueError("confirm_timeout_seconds must be positive.")
        if otp_timeout_seconds <= 0:
            raise ValueError("otp_timeout_seconds must be positive.")

        self.identity = identity
        self.agent = agent
        self.brief_engine = brief_engine
        self.memory_store = memory_store if memory_store is not None else agent.memory_store
        self.confirm_timeout_seconds = float(confirm_timeout_seconds)
        self.otp_timeout_seconds = float(otp_timeout_seconds)
        self.startup_warnings = list(startup_warnings or [])
        self.workspace_status = workspace_status

        self._op_lock = threading.Lock()
        self._approval_lock = threading.Lock()
        self._listeners_lock = threading.Lock()

        self._state: RuntimeState = RuntimeState.IDLE
        self._busy: bool = False
        self._shutdown_requested: bool = False
        self._last_emitted_tainted: bool = bool(agent.is_session_tainted)

        self._pending_confirm: _PendingConfirm | None = None
        self._pending_otp: _PendingOtp | None = None
        self._stop_speaking_hook: Callable[[], None] | None = None

        self._listeners: list[RuntimeEventListener] = []
        if on_event is not None:
            self._listeners.append(on_event)

        self.event_queue: queue.Queue[RuntimeEvent] = queue.Queue()
        self._work_queue: queue.Queue[_WorkItem | None] = queue.Queue()

        # Wire non-blocking UI approval bridges directly into ViernesAgent (zero input())
        self.agent.local_confirm_callback = self._handle_local_confirm
        self.agent.approval_callback = self._handle_otp_approval

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="assistant-runtime-worker",
            daemon=True,
        )
        self._worker.start()

    @classmethod
    def from_default_config(
        cls,
        *,
        challenge_notifier: ChallengeNotifier | None = None,
        on_event: RuntimeEventListener | None = None,
        confirm_timeout_seconds: float = 180.0,
        otp_timeout_seconds: float = 180.0,
    ) -> AssistantRuntime:
        """Build a live in-process runtime from config/*.yaml and .env with clean degradation."""
        load_dotenv()

        identity = load_identity()
        policies = load_policies()
        oj_config = load_openjarvis_config()

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "tu_api_key_aqui":
            raise RuntimeError(
                "Falta configurar GEMINI_API_KEY. Copia .env.example a .env y define tu clave real."
            )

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
        startup_warnings: list[str] = []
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
                mode_label = "solo lectura" if workspace_read_only else "lectura/escritura"
                workspace_status = f"activo ({mode_label})"
            else:
                workspace_status = "degradado a solo local (falta archivo OAuth)"
                startup_warnings.append(
                    f"WORKSPACE_ENABLED=true pero no existe '{google_creds_path}'. "
                    "Continuando solo con herramientas locales."
                )

        notifier = (
            challenge_notifier if challenge_notifier is not None else default_out_of_band_notifier
        )
        runner = ViernesRunner(
            verifier=verifier,
            audit_logger=audit_logger,
            config=oj_config,
            engine=active_engine,
            challenge_notifier=notifier,
        )
        agent = ViernesAgent(
            identity=identity,
            runner=runner,
            memory_store=memory_store,
            include_workspace_tools=include_workspace_tools,
        )

        brief_read_executor = None
        if include_workspace_tools:

            def _brief_read_via_runner(call: ToolCall) -> dict[str, Any]:
                if call.name not in ALLOWED_BRIEF_READ_TOOLS:
                    raise PermissionError(
                        f"/brief solo permite lecturas; bloqueada '{call.name}'."
                    )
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

        return cls(
            identity=identity,
            agent=agent,
            brief_engine=brief_engine,
            memory_store=memory_store,
            on_event=on_event,
            confirm_timeout_seconds=confirm_timeout_seconds,
            otp_timeout_seconds=otp_timeout_seconds,
            startup_warnings=startup_warnings,
            workspace_status=workspace_status,
        )

    @property
    def state(self) -> RuntimeState:
        with self._op_lock:
            return self._state

    @property
    def is_tainted(self) -> bool:
        return bool(self.agent.is_session_tainted)

    @property
    def is_busy(self) -> bool:
        with self._op_lock:
            return self._busy

    def subscribe(self, listener: RuntimeEventListener) -> Callable[[], None]:
        """Register a thread-safe event callback and return an unsubscribe function."""
        with self._listeners_lock:
            self._listeners.append(listener)

        def _unsubscribe() -> None:
            with self._listeners_lock:
                try:
                    self._listeners.remove(listener)
                except ValueError:
                    pass

        return _unsubscribe

    def list_startup_reminders(self) -> list[dict[str, Any]]:
        """Read due/today reminders safely for initial UI notification."""
        if self.memory_store is None:
            return []
        return self.memory_store.list_due_or_today_reminders()

    def _emit(
        self,
        event_type: RuntimeEventType,
        *,
        state: RuntimeState | None = None,
        text: str | None = None,
        brief_report: BriefReport | None = None,
        approval_prompt: ApprovalPrompt | None = None,
        audio_level: AudioLevelFrame | None = None,
        request_id: str | None = None,
        approved: bool | None = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RuntimeEvent:
        effective_state = state if state is not None else self.state
        event = RuntimeEvent(
            event_type=event_type,
            state=effective_state,
            tainted=self.is_tainted,
            text=text,
            brief_report=brief_report,
            approval_prompt=approval_prompt,
            audio_level=audio_level,
            request_id=request_id,
            approved=approved,
            error=error,
            metadata=dict(metadata) if metadata else {},
        )
        self.event_queue.put(event)
        with self._listeners_lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                # Isolate listener failures so the serial worker thread never dies.
                pass
        return event

    def _set_state(self, new_state: RuntimeState, *, emit: bool = True) -> None:
        with self._op_lock:
            changed = self._state is not new_state
            self._state = new_state
        if emit and changed:
            self._emit(RuntimeEventType.STATE_CHANGED, state=new_state)

    def _sync_taint_event(self) -> None:
        current = self.is_tainted
        if current != self._last_emitted_tainted:
            self._last_emitted_tainted = current
            self._emit(
                RuntimeEventType.TAINT_CHANGED,
                text=(
                    "Sesión marcada con datos externos (confirmaciones reforzadas hasta /reset)."
                    if current
                    else "Estado de datos externos limpiado."
                ),
            )

    def _enqueue_operation(self, item: _WorkItem) -> bool:
        with self._op_lock:
            if self._shutdown_requested:
                closed = True
                busy = False
                current_state = self._state
            elif self._busy:
                closed = False
                busy = True
                current_state = self._state
            else:
                closed = False
                busy = False
                self._busy = True
                current_state = self._state

        if closed:
            self._emit(
                RuntimeEventType.NOTICE,
                state=current_state,
                text="El asistente ya se está cerrando.",
                metadata={"code": "shutdown"},
            )
            return False

        if busy:
            self._emit(
                RuntimeEventType.NOTICE,
                state=current_state,
                text=(
                    "Hay una solicitud en curso; espera a que termine o resuelve la "
                    "aprobación pendiente."
                ),
                metadata={"code": "busy", "rejected_operation": item.kind},
            )
            return False

        self._work_queue.put(item)
        return True

    def send_message(self, text: str, deep: bool = False) -> bool:
        """Schedule a single chat turn on the serial worker thread."""
        cleaned = text.strip()
        if not cleaned:
            self._emit(
                RuntimeEventType.NOTICE,
                text="Escribe un mensaje antes de enviar.",
                metadata={"code": "empty_message"},
            )
            return False
        return self._enqueue_operation(
            _WorkItem(kind="send_message", payload={"text": cleaned, "deep": bool(deep)})
        )

    def run_brief(self) -> bool:
        """Schedule a read-only /brief run on the serial worker thread."""
        return self._enqueue_operation(_WorkItem(kind="run_brief"))

    def reset_session(self) -> bool:
        """Schedule conversation + taint reset on the serial worker thread."""
        return self._enqueue_operation(_WorkItem(kind="reset_session"))

    def mark_reminder_done(self, reminder_id: int) -> bool:
        """Schedule marking a local SQLite reminder as completed."""
        return self._enqueue_operation(
            _WorkItem(kind="mark_reminder_done", payload={"reminder_id": int(reminder_id)})
        )

    def delete_reminder(self, reminder_id: int) -> bool:
        """Schedule physically deleting a local SQLite reminder."""
        return self._enqueue_operation(
            _WorkItem(kind="delete_reminder", payload={"reminder_id": int(reminder_id)})
        )

    def forget_memory(self, memory_id: int) -> bool:
        """Schedule deleting a local SQLite memory record."""
        return self._enqueue_operation(
            _WorkItem(kind="forget_memory", payload={"memory_id": int(memory_id)})
        )

    def register_stop_speaking_hook(self, hook: Callable[[], None] | None) -> None:
        """Register an optional UI/voice callback invoked by stop_speaking()."""
        with self._op_lock:
            self._stop_speaking_hook = hook

    def set_voice_state(self, new_state: RuntimeState) -> bool:
        """Transition voice states (idle/listening/speaking) without overriding active turns."""
        allowed_voice_states = {
            RuntimeState.IDLE,
            RuntimeState.LISTENING,
            RuntimeState.SPEAKING,
        }
        if new_state not in allowed_voice_states:
            raise ValueError(
                f"set_voice_state solo acepta idle, listening o speaking; recibido: {new_state}"
            )

        protected_states = {
            RuntimeState.THINKING,
            RuntimeState.AWAITING_CONFIRM,
            RuntimeState.AWAITING_OTP,
        }
        with self._op_lock:
            if self._shutdown_requested or self._state in protected_states:
                return False
            changed = self._state is not new_state
            self._state = new_state

        if changed:
            self._emit(RuntimeEventType.STATE_CHANGED, state=new_state)
        return True

    def emit_audio_level(
        self,
        rms: float,
        low: float = 0.0,
        mid: float = 0.0,
        high: float = 0.0,
    ) -> RuntimeEvent:
        """Emit a clamped [0.0, 1.0] AudioLevelFrame event for audio-reactive UIs."""
        frame = AudioLevelFrame(rms=rms, low=low, mid=mid, high=high)
        return self._emit(
            RuntimeEventType.AUDIO_LEVEL,
            audio_level=frame,
        )

    def emit_voice_error(self, message: str) -> RuntimeEvent:
        """Emit a non-fatal voice error and gracefully return voice states to idle."""
        cleaned = message.strip() or "Error de audio no especificado."
        with self._op_lock:
            reset_to_idle = self._state in {RuntimeState.LISTENING, RuntimeState.SPEAKING}
            if reset_to_idle:
                self._state = RuntimeState.IDLE
        if reset_to_idle:
            self._emit(RuntimeEventType.STATE_CHANGED, state=RuntimeState.IDLE)
            self._emit(RuntimeEventType.AUDIO_LEVEL, audio_level=ZERO_AUDIO_LEVEL)
        return self._emit(
            RuntimeEventType.VOICE_ERROR,
            error=cleaned,
            metadata={"source": "voice"},
        )

    def submit_voice_transcript(self, transcript: str, deep: bool = False) -> bool:
        """Route a speech transcript into send_message while strictly forbidding auto-approval.

        Security invariant: voice transcripts NEVER auto-approve Nivel 2 or Nivel 3 prompts.
        """
        cleaned = transcript.strip()
        if not cleaned:
            self._emit(
                RuntimeEventType.NOTICE,
                text="Transcripción de voz vacía.",
                metadata={"code": "empty_transcript"},
            )
            return False

        with self._approval_lock:
            approval_pending = (
                self._pending_confirm is not None or self._pending_otp is not None
            )
        if approval_pending:
            self._emit(
                RuntimeEventType.NOTICE,
                text=(
                    "Hay una aprobación pendiente en pantalla. "
                    "La transcripción de voz nunca aprueba acciones automáticamente."
                ),
                metadata={"code": "approval_pending", "source": "voice"},
            )
            return False

        self._emit(
            RuntimeEventType.TRANSCRIPT,
            text=cleaned,
            metadata={"source": "voice", "deep": bool(deep)},
        )
        return self._enqueue_operation(
            _WorkItem(
                kind="send_message",
                payload={"text": cleaned, "deep": bool(deep), "voice_mode": True},
            )
        )

    def stop_speaking(self) -> bool:
        """Stop active TTS playback cleanly and return from speaking to idle."""
        with self._op_lock:
            hook = self._stop_speaking_hook
            was_speaking = self._state is RuntimeState.SPEAKING
            if was_speaking:
                self._state = RuntimeState.IDLE

        if hook is not None:
            try:
                hook()
            except Exception:
                pass

        if was_speaking:
            self._emit(RuntimeEventType.AUDIO_LEVEL, audio_level=ZERO_AUDIO_LEVEL)
            self._emit(RuntimeEventType.STATE_CHANGED, state=RuntimeState.IDLE)
        return was_speaking

    def submit_local_confirm(self, request_id: str, approved: bool) -> bool:
        """Resolve a pending Nivel 2 local confirmation without blocking the UI thread."""
        with self._approval_lock:
            pending = self._pending_confirm
            if pending is None or pending.request_id != request_id:
                return False
            pending.approved = bool(approved)
            pending.cancelled = not bool(approved)
            pending.event.set()
            return True

    def submit_otp(
        self,
        request_id: str,
        code: str | None,
        *,
        channel: ApprovalChannel | str = ApprovalChannel.DTMF,
        stt_confidence: float | None = None,
    ) -> bool:
        """Resolve a pending Nivel 3 OTP prompt (pass code=None to cancel fail-closed)."""
        with self._approval_lock:
            pending = self._pending_otp
            if pending is None or pending.request_id != request_id:
                return False
            cleaned_code = code.strip() if isinstance(code, str) else ""
            if not cleaned_code:
                pending.code = None
                pending.cancelled = True
            else:
                pending.code = cleaned_code
                pending.channel = channel
                pending.stt_confidence = stt_confidence
                pending.cancelled = False
            pending.event.set()
            return True

    def shutdown(self, timeout: float = 5.0) -> None:
        """Fail-closed shutdown: cancel pending approvals and join the serial worker cleanly."""
        with self._op_lock:
            self._shutdown_requested = True

        with self._approval_lock:
            if self._pending_confirm is not None:
                self._pending_confirm.approved = False
                self._pending_confirm.cancelled = True
                self._pending_confirm.event.set()
            if self._pending_otp is not None:
                self._pending_otp.code = None
                self._pending_otp.cancelled = True
                self._pending_otp.event.set()

        self._work_queue.put(None)
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=timeout)

    def _is_shutdown_requested(self) -> bool:
        with self._op_lock:
            return self._shutdown_requested

    def _handle_local_confirm(self, tool_call: ToolCall, reason: str) -> bool:
        """Worker-thread bridge for Nivel 2 local confirmation (fail-closed)."""
        if self._is_shutdown_requested():
            return False

        request_id = f"confirm-{uuid4()}"
        pending = _PendingConfirm(request_id=request_id)
        with self._approval_lock:
            if self._is_shutdown_requested():
                return False
            self._pending_confirm = pending

        prompt = build_approval_prompt(
            tool_call,
            level=2,
            request_id=request_id,
            reason=reason,
        )
        self._sync_taint_event()
        self._set_state(RuntimeState.AWAITING_CONFIRM)
        self._emit(
            RuntimeEventType.APPROVAL_REQUESTED,
            state=RuntimeState.AWAITING_CONFIRM,
            text=prompt.summary,
            approval_prompt=prompt,
            request_id=request_id,
            metadata={"spoken_notice": "Necesito tu confirmación en pantalla."},
        )

        signaled = pending.event.wait(timeout=self.confirm_timeout_seconds)

        with self._approval_lock:
            if self._pending_confirm is pending:
                self._pending_confirm = None
            shutdown_now = self._is_shutdown_requested()
            approved = bool(signaled and pending.approved and not pending.cancelled and not shutdown_now)

        if shutdown_now:
            resolution_reason = "shutdown"
        elif not signaled:
            resolution_reason = "timeout"
        elif approved:
            resolution_reason = "local_confirmed"
        else:
            resolution_reason = "user_cancelled"

        self._emit(
            RuntimeEventType.APPROVAL_RESOLVED,
            request_id=request_id,
            approved=approved,
            metadata={"level": 2, "tool_name": tool_call.name, "reason": resolution_reason},
        )
        if not shutdown_now:
            self._set_state(RuntimeState.THINKING)
        return approved

    def _handle_otp_approval(
        self,
        tool_call: ToolCall,
        request: ApprovalRequest,
        last_decision: Decision | None,
    ) -> tuple[ApprovalChannel | str, str, float | None] | None:
        """Worker-thread bridge for Nivel 3 OTP verification (fail-closed, zero OTP leakage)."""
        if self._is_shutdown_requested():
            return None

        pending = _PendingOtp(request_id=request.id)
        with self._approval_lock:
            if self._is_shutdown_requested():
                return None
            self._pending_otp = pending

        prompt = build_approval_prompt(
            tool_call,
            level=3,
            request_id=request.id,
            request=request,
            last_decision=last_decision,
        )
        self._sync_taint_event()
        self._set_state(RuntimeState.AWAITING_OTP)
        self._emit(
            RuntimeEventType.APPROVAL_REQUESTED,
            state=RuntimeState.AWAITING_OTP,
            text=prompt.summary,
            approval_prompt=prompt,
            request_id=request.id,
            metadata={"spoken_notice": "Necesito tu código de verificación en pantalla."},
        )

        signaled = pending.event.wait(timeout=self.otp_timeout_seconds)

        with self._approval_lock:
            if self._pending_otp is pending:
                self._pending_otp = None
            shutdown_now = self._is_shutdown_requested()
            entered_code = pending.code
            channel = pending.channel
            stt_confidence = pending.stt_confidence
            cancelled = pending.cancelled
            # Clear code from transient wait object immediately
            pending.code = None

        if shutdown_now or not signaled or cancelled or not entered_code:
            reason = (
                "shutdown"
                if shutdown_now
                else ("timeout" if not signaled else "user_cancelled")
            )
            self._emit(
                RuntimeEventType.APPROVAL_RESOLVED,
                request_id=request.id,
                approved=False,
                metadata={"level": 3, "tool_name": tool_call.name, "reason": reason},
            )
            if not shutdown_now:
                self._set_state(RuntimeState.THINKING)
            return None

        channel_label = channel.value if isinstance(channel, ApprovalChannel) else str(channel)
        self._emit(
            RuntimeEventType.APPROVAL_RESOLVED,
            request_id=request.id,
            approved=None,
            metadata={
                "level": 3,
                "tool_name": tool_call.name,
                "reason": "otp_submitted",
                "channel": channel_label,
            },
        )
        self._set_state(RuntimeState.THINKING)
        return channel, entered_code, stt_confidence

    def _worker_loop(self) -> None:
        while True:
            item = self._work_queue.get()
            if item is None:
                with self._op_lock:
                    self._busy = False
                return

            had_error = False
            error_msg: str | None = None
            try:
                self._execute_work_item(item)
            except Exception as exc:
                had_error = True
                error_msg = f"Error en operación '{item.kind}': {exc}"
            finally:
                self._sync_taint_event()
                with self._op_lock:
                    target_state = RuntimeState.ERROR if had_error else RuntimeState.IDLE
                    state_changed = self._state is not target_state
                    self._state = target_state
                    self._busy = False
                if state_changed:
                    self._emit(RuntimeEventType.STATE_CHANGED, state=target_state)
                if had_error and error_msg is not None:
                    self._emit(
                        RuntimeEventType.ERROR,
                        state=RuntimeState.ERROR,
                        error=error_msg,
                        metadata={"operation": item.kind},
                    )

    def _agent_supports_ephemeral_instruction(self) -> bool:
        try:
            sig = inspect.signature(self.agent.send_message)
            return "ephemeral_instruction" in sig.parameters
        except (TypeError, ValueError):
            return False

    def _execute_work_item(self, item: _WorkItem) -> None:
        kind = item.kind

        if kind == "send_message":
            self._set_state(RuntimeState.THINKING)
            text = str(item.payload["text"])
            deep = bool(item.payload.get("deep", False))
            voice_mode = bool(item.payload.get("voice_mode", False))

            t0 = time.perf_counter()
            if voice_mode and self._agent_supports_ephemeral_instruction():
                reply = self.agent.send_message(
                    text,
                    use_deep=deep,
                    ephemeral_instruction=VOICE_EAR_MODE_INSTRUCTION,
                )
            else:
                reply = self.agent.send_message(text, use_deep=deep)
            agent_ms = int((time.perf_counter() - t0) * 1000)

            self._sync_taint_event()
            self._emit(
                RuntimeEventType.ASSISTANT_MESSAGE,
                text=reply,
                metadata={
                    "deep": deep,
                    "voice_mode": voice_mode,
                    "agent_ms": agent_ms,
                    "model": self.agent.deep_model if deep else self.agent.model,
                },
            )
            return

        if kind == "run_brief":
            if self.brief_engine is None:
                raise RuntimeError("BriefEngine no está configurado en el runtime.")
            self._set_state(RuntimeState.THINKING)
            report = self.brief_engine.generate_brief()
            self.agent.register_brief_report(report)
            self._sync_taint_event()
            rendered = format_brief_terminal(report, assistant_name=self.identity.name)
            self._emit(
                RuntimeEventType.BRIEF_READY,
                text=rendered,
                brief_report=report,
                metadata={"config_source": report.config_source},
            )
            return

        if kind == "reset_session":
            self._set_state(RuntimeState.THINKING)
            self.agent.reset_conversation()
            self._sync_taint_event()
            self._emit(
                RuntimeEventType.NOTICE,
                text="Contexto de conversación y estado de datos externos reiniciados.",
                metadata={"action": "reset_session"},
            )
            return

        if kind == "mark_reminder_done":
            if self.memory_store is None:
                raise RuntimeError("MemoryStore no está configurado en el runtime.")
            reminder_id = int(item.payload["reminder_id"])
            if reminder_id <= 0:
                raise ValueError("El ID del recordatorio debe ser un entero positivo.")
            self._set_state(RuntimeState.THINKING)
            updated = self.memory_store.mark_reminder_done(reminder_id)
            msg = (
                f"Recordatorio #{reminder_id} marcado como completado."
                if updated
                else f"No se encontró un recordatorio pendiente con ID #{reminder_id}."
            )
            self._emit(
                RuntimeEventType.NOTICE,
                text=msg,
                metadata={
                    "action": "mark_reminder_done",
                    "reminder_id": reminder_id,
                    "updated": updated,
                },
            )
            return

        if kind == "delete_reminder":
            if self.memory_store is None:
                raise RuntimeError("MemoryStore no está configurado en el runtime.")
            reminder_id = int(item.payload["reminder_id"])
            if reminder_id <= 0:
                raise ValueError("El ID del recordatorio debe ser un entero positivo.")
            self._set_state(RuntimeState.THINKING)
            deleted = self.memory_store.delete_reminder(reminder_id)
            msg = (
                f"Recordatorio #{reminder_id} eliminado permanentemente."
                if deleted
                else f"No se encontró un recordatorio con ID #{reminder_id}."
            )
            self._emit(
                RuntimeEventType.NOTICE,
                text=msg,
                metadata={
                    "action": "delete_reminder",
                    "reminder_id": reminder_id,
                    "deleted": deleted,
                },
            )
            return

        if kind == "forget_memory":
            if self.memory_store is None:
                raise RuntimeError("MemoryStore no está configurado en el runtime.")
            memory_id = int(item.payload["memory_id"])
            if memory_id <= 0:
                raise ValueError("El ID del recuerdo debe ser un entero positivo.")
            self._set_state(RuntimeState.THINKING)
            deleted = self.memory_store.forget(memory_id)
            msg = (
                f"Recuerdo #{memory_id} eliminado de la memoria local."
                if deleted
                else f"No se encontró un recuerdo con ID #{memory_id}."
            )
            self._emit(
                RuntimeEventType.NOTICE,
                text=msg,
                metadata={
                    "action": "forget_memory",
                    "memory_id": memory_id,
                    "deleted": deleted,
                },
            )
            return

        raise ValueError(f"Operación desconocida en el runtime: {kind}")
