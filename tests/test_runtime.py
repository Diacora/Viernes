from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from src.adapters.openjarvis_runner import OpenJarvisConfig, ToolCall, ViernesRunner
from src.brain.gemini_agent import ViernesAgent
from src.config_loader import ApprovalPolicyConfig, IdentityConfig
from src.core.brief import BriefEngine, BriefReport, PrioritiesConfig
from src.core.runtime import (
    AssistantRuntime,
    RuntimeEvent,
    RuntimeEventType,
    RuntimeState,
)
from src.gate.models import ApprovalChannel, ApprovalRequest
from src.gate.verifier import ApprovalVerifier
from src.memory.store import MemoryStore
from src.telemetry.audit_log import AuditLogger


@dataclass
class _FakeStep:
    type: str
    name: str = ""
    id: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class _FakeInteraction:
    id: str
    output_text: str = ""
    steps: list[_FakeStep] = field(default_factory=list)


class _ScriptedGeminiClient:
    """Thread-safe deterministic Gemini Interactions client for offline runtime tests."""

    def __init__(self, responses: list[_FakeInteraction | Exception | Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.interactions = self

    def create(self, **kwargs: Any) -> _FakeInteraction:
        with self._lock:
            self.calls.append(dict(kwargs))
            if not self._responses:
                return _FakeInteraction(id="ix-fallback", output_text="OK")
            next_item = self._responses.pop(0)

        if callable(next_item):
            next_item = next_item(kwargs)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _RecordingEngine:
    engine_name = "recording-test-engine"

    def __init__(self) -> None:
        self.executed_calls: list[ToolCall] = []

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        del sandbox_dir
        self.executed_calls.append(tool_call)
        if tool_call.name == "shell_exec":
            return {
                "command": tool_call.args.get("command", ""),
                "returncode": 0,
                "stdout": "Python 3.14.7\n",
                "stderr": "",
            }
        if tool_call.name == "gmail_send":
            return {
                "sent": True,
                "message_id": "sent-msg-1",
                "to": tool_call.args.get("to", ""),
                "subject": tool_call.args.get("subject", ""),
            }
        if tool_call.name == "gmail_read":
            return {
                "message_id": tool_call.args.get("message_id", "m1"),
                "from": "sender@example.org",
                "subject": "Nota externa",
                "body": "Contenido externo para prueba.",
            }
        return {"ok": True, "tool": tool_call.name}


def _make_identity() -> IdentityConfig:
    return IdentityConfig(name="AsistenteTest", aliases=["AsistenteTest"], locale="es-MX")


def _make_policy() -> ApprovalPolicyConfig:
    return ApprovalPolicyConfig(
        ttl_seconds=180,
        max_attempts=2,
        channels_allowed=[ApprovalChannel.DTMF, ApprovalChannel.VOICE],
        require_dtmf_fallback_on_low_confidence=True,
        min_stt_confidence=0.85,
    )


def _make_oj_config(tmp_path: Path) -> OpenJarvisConfig:
    return OpenJarvisConfig(
        repository="open-jarvis/OpenJarvis",
        pinned_ref="PLACEHOLDER_PIN_UNTIL_SPRINT_RELEASE",
        high_impact_tools=["shell_exec"],
        sandbox_dir=str(tmp_path / ".sandbox"),
    )


def _wait_for_event(
    events: list[RuntimeEvent],
    predicate: Any,
    *,
    timeout: float = 3.0,
) -> RuntimeEvent:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for ev in list(events):
            if predicate(ev):
                return ev
        time.sleep(0.01)
    raise AssertionError(
        f"Timed out waiting for matching RuntimeEvent. Seen: {[e.event_type for e in events]}"
    )


def _build_stack(
    tmp_path: Path,
    responses: list[Any],
    *,
    include_workspace_tools: bool = True,
    brief_engine: BriefEngine | None = None,
    confirm_timeout_seconds: float = 5.0,
    otp_timeout_seconds: float = 5.0,
) -> tuple[
    AssistantRuntime,
    _RecordingEngine,
    _ScriptedGeminiClient,
    list[tuple[ApprovalRequest, str]],
    list[RuntimeEvent],
    MemoryStore,
]:
    memory_store = MemoryStore(db_path=tmp_path / "memory.db")
    audit_logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    verifier = ApprovalVerifier(policy=_make_policy(), audit_logger=audit_logger)
    engine = _RecordingEngine()
    captured_otps: list[tuple[ApprovalRequest, str]] = []

    def _notifier(request: ApprovalRequest, plain_code: str) -> None:
        captured_otps.append((request, plain_code))

    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=_make_oj_config(tmp_path),
        engine=engine,
        challenge_notifier=_notifier,
    )
    client = _ScriptedGeminiClient(responses)
    identity = _make_identity()
    agent = ViernesAgent(
        identity=identity,
        runner=runner,
        client=client,
        memory_store=memory_store,
        include_workspace_tools=include_workspace_tools,
    )
    events: list[RuntimeEvent] = []
    runtime = AssistantRuntime(
        identity=identity,
        agent=agent,
        brief_engine=brief_engine,
        memory_store=memory_store,
        on_event=events.append,
        confirm_timeout_seconds=confirm_timeout_seconds,
        otp_timeout_seconds=otp_timeout_seconds,
    )
    return runtime, engine, client, captured_otps, events, memory_store


def test_runtime_state_transitions_idle_thinking_idle_and_error(tmp_path: Path) -> None:
    runtime, _, client, _, events, _ = _build_stack(
        tmp_path,
        [
            _FakeInteraction(id="ix-1", output_text="Hola desde el modelo."),
            RuntimeError("Fallo simulado de red"),
        ],
    )
    try:
        assert runtime.state is RuntimeState.IDLE

        assert runtime.send_message("Hola", deep=True) is True
        msg_event = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert msg_event.text == "Hola desde el modelo."
        assert msg_event.metadata.get("deep") is True
        assert client.calls[0]["model"] == runtime.agent.deep_model

        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )
        state_seq = [
            e.state for e in events if e.event_type is RuntimeEventType.STATE_CHANGED
        ]
        assert state_seq[:2] == [RuntimeState.THINKING, RuntimeState.IDLE]

        # Now trigger an error turn -> idle -> thinking -> error
        assert runtime.send_message("Provoca error") is True
        err_event = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ERROR,
        )
        assert "Fallo simulado de red" in (err_event.error or "")
        assert runtime.state is RuntimeState.ERROR
    finally:
        runtime.shutdown()


def test_runtime_rejects_concurrent_request_cleanly(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def _blocking_turn(_kwargs: dict[str, Any]) -> _FakeInteraction:
        started.set()
        release.wait(timeout=3.0)
        return _FakeInteraction(id="ix-slow", output_text="Turno lento completado.")

    runtime, _, client, _, events, _ = _build_stack(tmp_path, [_blocking_turn])
    try:
        assert runtime.send_message("Primer turno") is True
        assert started.wait(timeout=2.0)

        # Second concurrent call must be rejected immediately with a busy notice
        assert runtime.send_message("Segundo turno concurrente") is False
        busy_event = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.NOTICE
            and e.metadata.get("code") == "busy",
        )
        assert busy_event.state in {RuntimeState.IDLE, RuntimeState.THINKING}

        release.set()
        done_event = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert done_event.text == "Turno lento completado."
        assert len(client.calls) == 1
    finally:
        release.set()
        runtime.shutdown()


def test_runtime_level2_local_confirm_approve_cancel_timeout_and_shutdown(tmp_path: Path) -> None:
    def _send_email_call(call_id: str) -> _FakeInteraction:
        return _FakeInteraction(
            id=f"ix-{call_id}",
            steps=[
                _FakeStep(
                    type="function_call",
                    name="gmail_send",
                    id=call_id,
                    arguments={
                        "to": "dest@example.org",
                        "subject": "Asunto prueba",
                        "body": "Cuerpo completo de prueba",
                    },
                )
            ],
        )

    # 1. Approve Nivel 2
    runtime, engine, _, _, events, _ = _build_stack(
        tmp_path / "approve",
        [_send_email_call("fc-1"), _FakeInteraction(id="ix-2", output_text="Correo enviado.")],
    )
    try:
        assert runtime.send_message("Envía el correo") is True
        req_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
        )
        assert req_ev.approval_prompt is not None
        assert req_ev.approval_prompt.level == 2
        assert req_ev.approval_prompt.tool_name == "gmail_send"
        assert req_ev.approval_prompt.raw_fields["Para"] == "dest@example.org"
        assert req_ev.approval_prompt.raw_fields["Cuerpo"] == "Cuerpo completo de prueba"
        assert runtime.state is RuntimeState.AWAITING_CONFIRM

        assert runtime.submit_local_confirm(req_ev.approval_prompt.request_id, True) is True
        reply_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert reply_ev.text == "Correo enviado."
        assert [c.name for c in engine.executed_calls] == ["gmail_send"]
    finally:
        runtime.shutdown()

    # 2. Cancel Nivel 2
    runtime2, engine2, _, _, events2, _ = _build_stack(
        tmp_path / "cancel",
        [_send_email_call("fc-2"), _FakeInteraction(id="ix-2", output_text="Envío cancelado.")],
    )
    try:
        assert runtime2.send_message("Envía el correo") is True
        req_ev = _wait_for_event(
            events2,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
        )
        assert req_ev.approval_prompt is not None
        assert runtime2.submit_local_confirm(req_ev.approval_prompt.request_id, False) is True
        _wait_for_event(
            events2,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert engine2.executed_calls == []
    finally:
        runtime2.shutdown()

    # 3. Timeout Nivel 2 -> fail-closed
    runtime3, engine3, _, _, events3, _ = _build_stack(
        tmp_path / "timeout",
        [_send_email_call("fc-3"), _FakeInteraction(id="ix-2", output_text="Expiró confirmación.")],
        confirm_timeout_seconds=0.12,
    )
    try:
        assert runtime3.send_message("Envía el correo") is True
        res_ev = _wait_for_event(
            events3,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_RESOLVED,
            timeout=2.0,
        )
        assert res_ev.approved is False
        assert res_ev.metadata.get("reason") == "timeout"
        _wait_for_event(
            events3,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
            timeout=2.0,
        )
        assert engine3.executed_calls == []
    finally:
        runtime3.shutdown()

    # 4. Shutdown while awaiting Nivel 2 -> fail-closed without hanging
    runtime4, engine4, _, _, events4, _ = _build_stack(
        tmp_path / "shutdown",
        [_send_email_call("fc-4"), _FakeInteraction(id="ix-2", output_text="Cancelado por cierre.")],
        confirm_timeout_seconds=30.0,
    )
    assert runtime4.send_message("Envía el correo") is True
    _wait_for_event(
        events4,
        lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
    )
    t0 = time.monotonic()
    runtime4.shutdown(timeout=3.0)
    assert (time.monotonic() - t0) < 2.0
    assert not runtime4._worker.is_alive()
    assert engine4.executed_calls == []


def test_runtime_level3_shell_exec_otp_success_cancel_no_leak_and_shutdown(tmp_path: Path) -> None:
    def _shell_call(call_id: str) -> _FakeInteraction:
        return _FakeInteraction(
            id=f"ix-{call_id}",
            steps=[
                _FakeStep(
                    type="function_call",
                    name="shell_exec",
                    id=call_id,
                    arguments={"command": "python --version"},
                )
            ],
        )

    # 1. Valid OTP execution + zero OTP leakage in any RuntimeEvent or Gemini payload
    runtime, engine, client, captured_otps, events, _ = _build_stack(
        tmp_path / "otp_ok",
        [_shell_call("fc-sh-1"), _FakeInteraction(id="ix-2", output_text="Python 3.14.7")],
    )
    try:
        assert runtime.send_message("Muestra versión de python") is True
        req_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
        )
        assert req_ev.approval_prompt is not None
        assert req_ev.approval_prompt.level == 3
        assert req_ev.approval_prompt.tool_name == "shell_exec"
        assert req_ev.approval_prompt.raw_fields["Comando"] == "python --version"
        assert runtime.state is RuntimeState.AWAITING_OTP
        assert len(captured_otps) == 1
        out_of_band_req, plain_code = captured_otps[0]
        assert req_ev.approval_prompt.request_id == out_of_band_req.id

        assert runtime.submit_otp(out_of_band_req.id, plain_code) is True
        reply_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert reply_ev.text == "Python 3.14.7"
        assert [c.name for c in engine.executed_calls] == ["shell_exec"]

        # Strict check: plaintext OTP must NEVER appear in any serialized RuntimeEvent or LLM payload
        serialized_events = json.dumps(
            [e.model_dump(mode="json") for e in events],
            ensure_ascii=False,
        )
        assert plain_code not in serialized_events
        serialized_llm = json.dumps(client.calls, default=str, ensure_ascii=False)
        assert plain_code not in serialized_llm
    finally:
        runtime.shutdown()

    # 2. Cancel Nivel 3 OTP -> shell_exec never runs
    runtime2, engine2, _, captured_otps2, events2, _ = _build_stack(
        tmp_path / "otp_cancel",
        [_shell_call("fc-sh-2"), _FakeInteraction(id="ix-2", output_text="Comando cancelado.")],
    )
    try:
        assert runtime2.send_message("Ejecuta comando") is True
        req_ev = _wait_for_event(
            events2,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
        )
        assert req_ev.approval_prompt is not None
        assert len(captured_otps2) == 1
        assert runtime2.submit_otp(req_ev.approval_prompt.request_id, None) is True
        _wait_for_event(
            events2,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert engine2.executed_calls == []
    finally:
        runtime2.shutdown()

    # 3. Shutdown while awaiting Nivel 3 OTP -> fail-closed without hanging
    runtime3, engine3, _, _, events3, _ = _build_stack(
        tmp_path / "otp_shutdown",
        [_shell_call("fc-sh-3"), _FakeInteraction(id="ix-2", output_text="Cancelado por cierre.")],
        otp_timeout_seconds=30.0,
    )
    assert runtime3.send_message("Ejecuta comando") is True
    _wait_for_event(
        events3,
        lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
    )
    t0 = time.monotonic()
    runtime3.shutdown(timeout=3.0)
    assert (time.monotonic() - t0) < 2.0
    assert not runtime3._worker.is_alive()
    assert engine3.executed_calls == []


def test_runtime_brief_emits_report_taints_session_until_reset_and_zero_writes(
    tmp_path: Path,
) -> None:
    memory_store = MemoryStore(db_path=tmp_path / "brief_mem.db")
    rem_id = int(memory_store.add_reminder("Renovar seguro", "2026-12-19T12:00:00Z")["id"])
    mem_id = int(memory_store.remember("Prefiere respuestas directas", category="preferencias")["id"])

    read_calls: list[str] = []

    def _read_executor(call: ToolCall) -> dict[str, Any]:
        read_calls.append(call.name)
        if call.name == "calendar_list_events":
            return {"events": []}
        if call.name == "gmail_search":
            return {
                "messages": [
                    {
                        "message_id": "m-sec-1",
                        "from": "security@bank.example",
                        "subject": "Alerta de seguridad",
                        "snippet": "Verifica acceso reciente",
                        "date": "Sun, 20 Dec 2026 08:00:00 -0600",
                    }
                ]
            }
        if call.name == "gmail_read":
            return {
                "message_id": "m-sec-1",
                "from": "security@bank.example",
                "subject": "Alerta de seguridad",
                "body": "Se detectó un inicio de sesión.",
            }
        raise AssertionError(f"Unexpected write/tool in /brief: {call.name}")

    fixed_now = datetime(2026, 12, 20, 9, 0, 0, tzinfo=timezone.utc)
    brief_engine = BriefEngine(
        memory_store=memory_store,
        read_executor=_read_executor,
        priorities_config=PrioritiesConfig(timezone="UTC"),
        clock=lambda: fixed_now,
    )

    audit_logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    verifier = ApprovalVerifier(policy=_make_policy(), audit_logger=audit_logger)
    engine = _RecordingEngine()
    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=_make_oj_config(tmp_path),
        engine=engine,
        challenge_notifier=lambda _r, _c: None,
    )
    agent = ViernesAgent(
        identity=_make_identity(),
        runner=runner,
        client=_ScriptedGeminiClient([]),
        memory_store=memory_store,
        include_workspace_tools=True,
    )
    events: list[RuntimeEvent] = []
    runtime = AssistantRuntime(
        identity=_make_identity(),
        agent=agent,
        brief_engine=brief_engine,
        memory_store=memory_store,
        on_event=events.append,
    )
    try:
        assert runtime.is_tainted is False
        assert runtime.run_brief() is True

        brief_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.BRIEF_READY,
        )
        assert isinstance(brief_ev.brief_report, BriefReport)
        assert brief_ev.tainted is True
        assert runtime.is_tainted is True
        assert len(brief_ev.brief_report.overdue_reminders) == 1
        assert engine.executed_calls == []
        assert set(read_calls).issubset({"calendar_list_events", "gmail_search", "gmail_read"})

        # Wait until worker returns to IDLE before reset_session
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )

        # Reset clears taint back to False
        events.clear()
        assert runtime.reset_session() is True
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.TAINT_CHANGED and e.tainted is False,
        )
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )
        assert runtime.is_tainted is False

        # Direct reminder / memory helpers work cleanly on the serial worker
        events.clear()
        assert runtime.mark_reminder_done(rem_id) is True
        done_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.NOTICE
            and e.metadata.get("action") == "mark_reminder_done",
        )
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )
        assert done_ev.metadata.get("updated") is True

        events.clear()
        rem2_id = int(memory_store.add_reminder("Eliminar esto", "2026-12-25T10:00:00Z")["id"])
        assert runtime.delete_reminder(rem2_id) is True
        del_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.NOTICE
            and e.metadata.get("action") == "delete_reminder",
        )
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )
        assert del_ev.metadata.get("deleted") is True

        events.clear()
        assert runtime.forget_memory(mem_id) is True
        forget_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.NOTICE
            and e.metadata.get("action") == "forget_memory",
        )
        assert forget_ev.metadata.get("deleted") is True
    finally:
        runtime.shutdown()


def test_runtime_voice_states_audio_level_clamp_and_zero_qt_imports(tmp_path: Path) -> None:
    import ast

    runtime_src = Path("src/core/runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(runtime_src)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(
        mod.startswith(("PySide6", "PyQt", "qtpy")) for mod in imported_modules
    ), f"Forbidden Qt import found in runtime.py: {imported_modules}"

    runtime, _, _, _, events, _ = _build_stack(tmp_path, [])
    stop_hook_called = {"count": 0}
    runtime.register_stop_speaking_hook(lambda: stop_hook_called.__setitem__("count", stop_hook_called["count"] + 1))

    try:
        assert runtime.set_voice_state(RuntimeState.LISTENING) is True
        assert runtime.state is RuntimeState.LISTENING

        # Clamp negative, >1.0, NaN, and Inf cleanly into [0.0, 1.0]
        lvl_ev = runtime.emit_audio_level(
            rms=2.7,
            low=-0.4,
            mid=float("nan"),
            high=float("inf"),
        )
        assert lvl_ev.event_type is RuntimeEventType.AUDIO_LEVEL
        assert lvl_ev.audio_level is not None
        assert lvl_ev.audio_level.rms == 1.0
        assert lvl_ev.audio_level.low == 0.0
        assert lvl_ev.audio_level.mid == 0.0
        assert lvl_ev.audio_level.high == 0.0

        assert runtime.set_voice_state(RuntimeState.SPEAKING) is True
        assert runtime.state is RuntimeState.SPEAKING

        assert runtime.stop_speaking() is True
        assert stop_hook_called["count"] == 1
        assert runtime.state is RuntimeState.IDLE

        # Voice error gracefully returns speaking/listening state back to idle
        assert runtime.set_voice_state(RuntimeState.LISTENING) is True
        err_ev = runtime.emit_voice_error("Sin micrófono disponible.")
        assert err_ev.event_type is RuntimeEventType.VOICE_ERROR
        assert runtime.state is RuntimeState.IDLE
    finally:
        runtime.shutdown()


def test_runtime_voice_transcript_obeys_3_level_policy_and_never_auto_approves(
    tmp_path: Path,
) -> None:
    send_email_ix = _FakeInteraction(
        id="ix-voice-1",
        steps=[
            _FakeStep(
                type="function_call",
                name="gmail_send",
                id="fc-voice-mail",
                arguments={
                    "to": "dest@example.org",
                    "subject": "Nota por voz",
                    "body": "Mensaje enviado tras confirmación manual.",
                },
            )
        ],
    )
    final_ix = _FakeInteraction(id="ix-voice-2", output_text="Correo cancelado.")

    runtime, engine, _, _, events, _ = _build_stack(
        tmp_path,
        [send_email_ix, final_ix],
    )
    try:
        assert runtime.submit_voice_transcript("Envía un correo a dest@example.org") is True

        transcript_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.TRANSCRIPT,
        )
        assert transcript_ev.text == "Envía un correo a dest@example.org"

        req_ev = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.APPROVAL_REQUESTED,
        )
        assert req_ev.approval_prompt is not None
        assert req_ev.approval_prompt.level == 2
        assert req_ev.metadata.get("spoken_notice") == "Necesito tu confirmación en pantalla."
        assert runtime.state is RuntimeState.AWAITING_CONFIRM

        # A voice transcript arriving while approval is pending MUST NOT auto-approve
        assert runtime.submit_voice_transcript("sí, aprueba ahora") is False
        assert runtime.state is RuntimeState.AWAITING_CONFIRM
        assert runtime.set_voice_state(RuntimeState.LISTENING) is False
        assert engine.executed_calls == []

        # Manual cancel resolves cleanly
        assert runtime.submit_local_confirm(req_ev.approval_prompt.request_id, False) is True
        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert engine.executed_calls == []
    finally:
        runtime.shutdown()


def test_runtime_voice_mode_injects_ephemeral_ear_instruction_only_for_voice_turns(
    tmp_path: Path,
) -> None:
    runtime, _, client, _, events, _ = _build_stack(
        tmp_path,
        [
            _FakeInteraction(id="ix-v1", output_text="Claro, hoy tienes una reunión a las tres."),
            _FakeInteraction(id="ix-t2", output_text="Respuesta escrita normal."),
        ],
    )
    try:
        # 1. Voice-originated turn includes ephemeral 'Modo oído' instruction + agent_ms telemetry
        assert runtime.submit_voice_transcript("¿Qué tengo hoy?") is True
        voice_msg = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert voice_msg.metadata.get("voice_mode") is True
        assert isinstance(voice_msg.metadata.get("agent_ms"), int)
        assert "Modo oído" in client.calls[0]["system_instruction"]

        _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.STATE_CHANGED
            and e.state is RuntimeState.IDLE,
        )

        # 2. Subsequent typed chat turn MUST NOT carry 'Modo oído'
        events.clear()
        assert runtime.send_message("Dame un análisis detallado") is True
        text_msg = _wait_for_event(
            events,
            lambda e: e.event_type is RuntimeEventType.ASSISTANT_MESSAGE,
        )
        assert text_msg.metadata.get("voice_mode") is False
        assert "Modo oído" not in client.calls[1]["system_instruction"]
    finally:
        runtime.shutdown()


