from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# Must be set before Qt initializes a QApplication in headless/CI test runs.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit  # noqa: E402

from src.adapters.openjarvis_runner import OpenJarvisConfig, ToolCall, ViernesRunner  # noqa: E402
from src.brain.gemini_agent import ViernesAgent  # noqa: E402
from src.config_loader import ApprovalPolicyConfig, IdentityConfig  # noqa: E402
from src.core.brief import (  # noqa: E402
    BriefCalendarEvent,
    BriefEmailItem,
    BriefReminderItem,
    BriefReport,
    NoiseGroup,
    SuggestedAction,
)
from src.core.runtime import (  # noqa: E402
    ApprovalPrompt,
    AssistantRuntime,
    RuntimeEvent,
    RuntimeEventType,
    RuntimeState,
)
from src.gate.models import ApprovalChannel  # noqa: E402
from src.gate.verifier import ApprovalVerifier  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.telemetry.audit_log import AuditLogger  # noqa: E402
from src.ui.desktop_app import (  # noqa: E402
    DesktopController,
    ExpandableCardWindow,
    FloatingBubbleWidget,
    detect_slash_command_typo,
    parse_bubble_command,
    parse_desktop_args,
)
from src.ui.hotkey import (  # noqa: E402
    DEFAULT_VOICE_HOTKEY_ID,
    DEFAULT_VOICE_HOTKEY_LABEL,
    DEFAULT_VOICE_HOTKEY_VK,
    GlobalHotkeyManager,
)
from src.voice.interfaces import AudioLevelFrame  # noqa: E402


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


def _make_runtime(tmp_path: Path) -> AssistantRuntime:
    identity = IdentityConfig(name="AsistenteUI", aliases=["AsistenteUI"], locale="es-MX")
    policy = ApprovalPolicyConfig(
        ttl_seconds=180,
        max_attempts=2,
        channels_allowed=[ApprovalChannel.DTMF, ApprovalChannel.VOICE],
        require_dtmf_fallback_on_low_confidence=True,
        min_stt_confidence=0.85,
    )
    oj_cfg = OpenJarvisConfig(
        repository="open-jarvis/OpenJarvis",
        pinned_ref="PLACEHOLDER_PIN_UNTIL_SPRINT_RELEASE",
        high_impact_tools=["shell_exec"],
        sandbox_dir=str(tmp_path / ".sandbox"),
    )
    memory_store = MemoryStore(db_path=tmp_path / "ui_mem.db")
    audit_logger = AuditLogger(log_path=tmp_path / "ui_audit.jsonl")
    verifier = ApprovalVerifier(policy=policy, audit_logger=audit_logger)
    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_cfg,
        challenge_notifier=lambda _r, _c: None,
    )

    class _NoopClient:
        interactions = None

    agent = ViernesAgent(
        identity=identity,
        runner=runner,
        client=_NoopClient(),
        memory_store=memory_store,
    )
    return AssistantRuntime(identity=identity, agent=agent, memory_store=memory_store)


def _mock_hotkey(app: QApplication, *, ok: bool = True, voice: bool = False) -> GlobalHotkeyManager:
    kwargs: dict[str, Any] = {
        "app": app,
        "register_fn": (lambda *_a: ok),
        "unregister_fn": (lambda *_a: True),
        "platform_name": "win32",
    }
    if voice:
        kwargs.update(
            {
                "hotkey_id": DEFAULT_VOICE_HOTKEY_ID,
                "vk": DEFAULT_VOICE_HOTKEY_VK,
                "shortcut_label": DEFAULT_VOICE_HOTKEY_LABEL,
            }
        )
    return GlobalHotkeyManager(**kwargs)


def test_bubble_and_card_smoke_and_state_painting(qt_app: QApplication, tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    hotkey = _mock_hotkey(qt_app, ok=True)
    voice_hotkey = _mock_hotkey(qt_app, ok=True, voice=True)
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=hotkey,
        voice_hotkey_manager=voice_hotkey,
        enable_voice=False,
        enable_tray=False,
    )
    try:
        assert isinstance(controller.bubble, FloatingBubbleWidget)
        assert isinstance(controller.card, ExpandableCardWindow)
        assert "AsistenteUI" in controller.card.windowTitle()
        assert controller.card.tainted_badge.isHidden() is True

        # Render organic orb across ALL 7 RuntimeStates x audio levels (0.0, 0.3, 0.9) x tainted
        for tainted in (False, True):
            for state in RuntimeState:
                for energy in (0.0, 0.3, 0.9):
                    controller.bubble.set_runtime_state(state, tainted=tainted)
                    controller.bubble.set_audio_level(
                        AudioLevelFrame(
                            rms=energy,
                            low=energy * 0.9,
                            mid=energy * 0.8,
                            high=energy * 0.7,
                        )
                    )
                    controller.bubble._advance_pulse()
                    pixmap = controller.bubble.grab()
                    assert not pixmap.isNull()

        # Tainted badge becomes visible on TAINT_CHANGED(True) and hides on False
        controller.card.apply_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.TAINT_CHANGED,
                state=RuntimeState.IDLE,
                tainted=True,
                text="Sesión tainted",
            )
        )
        assert controller.card.tainted_badge.isHidden() is False

        controller.card.apply_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.TAINT_CHANGED,
                state=RuntimeState.IDLE,
                tainted=False,
                text="Limpio",
            )
        )
        assert controller.card.tainted_badge.isHidden() is True
    finally:
        controller.cleanup()


def test_brief_report_and_chat_render_html_payloads_as_literal_plain_text(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    card = ExpandableCardWindow(identity=runtime.identity, runtime=runtime)
    try:
        xss_script = "<script>alert(1)</script>"
        evil_link = '<a href="http://evil">clic</a>'

        report = BriefReport(
            generated_at=datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
            timezone_name="UTC",
            config_source="priorities.example.yaml",
            urgent=[
                BriefEmailItem(
                    message_id="m-xss",
                    sender="attacker@example.com",
                    subject=f"Alerta {xss_script}",
                    category="urgent",
                    summary=f"Haz {evil_link} ahora",
                )
            ],
            overdue_reminders=[
                BriefReminderItem(
                    reminder_id=1,
                    title=f"Recordatorio {xss_script}",
                    due_at_utc="2026-12-19T12:00:00Z",
                    due_at_local="2026-12-19T12:00:00+00:00",
                    overdue=True,
                )
            ],
            calendar_today=[
                BriefCalendarEvent(
                    event_id="ev-1",
                    summary=f"Reunión {evil_link}",
                    start_iso="2026-12-20T14:00:00Z",
                    end_iso="2026-12-20T15:00:00Z",
                    start_local="2026-12-20T14:00:00+00:00",
                    end_local="2026-12-20T15:00:00+00:00",
                )
            ],
            noise_summary=[
                NoiseGroup(
                    sender="news@example.com",
                    count=2,
                    sample_subjects=[f"Digest {evil_link}"],
                )
            ],
            suggested_actions=[
                SuggestedAction(index=1, text=f"Revisar {xss_script} manualmente")
            ],
            used_external_data=True,
        )

        card.apply_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.BRIEF_READY,
                state=RuntimeState.IDLE,
                tainted=True,
                brief_report=report,
            )
        )
        qt_app.processEvents()

        rendered_plain = card.brief_widget.all_plain_text()
        assert xss_script in rendered_plain
        assert evil_link in rendered_plain

        # Every QLabel inside the brief widget and card MUST enforce PlainText format
        for lbl in card.findChildren(QLabel):
            assert lbl.textFormat() == Qt.TextFormat.PlainText

        # Chat history also preserves literal HTML characters without interpreting RichText
        card.apply_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.ASSISTANT_MESSAGE,
                state=RuntimeState.IDLE,
                tainted=True,
                text=f"Payload: {xss_script} y {evil_link}",
            )
        )
        chat_text = card.chat_history.toPlainText()
        assert xss_script in chat_text
        assert evil_link in chat_text
    finally:
        card.allow_real_close()
        card.close()
        runtime.shutdown()


def test_otp_input_password_mode_and_immediate_clear_on_submit_and_cancel(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    submitted: list[tuple[str, str | None]] = []

    def _capture_submit_otp(request_id: str, code: str | None, **_kwargs: Any) -> bool:
        submitted.append((request_id, code))
        return True

    runtime.submit_otp = _capture_submit_otp  # type: ignore[method-assign]

    card = ExpandableCardWindow(identity=runtime.identity, runtime=runtime)
    try:
        assert card.otp_input.echoMode() == QLineEdit.EchoMode.Password

        prompt = ApprovalPrompt(
            level=3,
            request_id="req-otp-1",
            tool_name="shell_exec",
            summary="Autorización OTP requerida para 'shell_exec'.",
            raw_fields={"Herramienta": "shell_exec", "Comando": "python --version"},
            raw_banner="Comando: python --version",
            expires_at="2026-12-20T12:03:00+00:00",
        )
        card.show_approval_prompt(prompt)
        assert card.otp_panel.isHidden() is False
        assert "python --version" in card.otp_details.toPlainText()

        # 1. Submit clears QLineEdit immediately
        card.otp_input.setText("739201")
        card.submit_otp_btn.click()
        qt_app.processEvents()
        assert card.otp_input.text() == ""
        assert submitted == [("req-otp-1", "739201")]
        assert "739201" not in card.otp_details.toPlainText()
        assert "739201" not in card.chat_history.toPlainText()

        # 2. Cancel clears QLineEdit immediately and submits None
        card.show_approval_prompt(prompt.model_copy(update={"request_id": "req-otp-2"}))
        card.otp_input.setText("999999")
        card.cancel_otp_btn.click()
        qt_app.processEvents()
        assert card.otp_input.text() == ""
        assert submitted[-1] == ("req-otp-2", None)
    finally:
        card.allow_real_close()
        card.close()
        runtime.shutdown()


def test_global_hotkey_registration_failure_degrades_cleanly(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    unregistered = {"called": False}

    def _failing_register(*_args: Any) -> bool:
        return False

    def _track_unregister(*_args: Any) -> bool:
        unregistered["called"] = True
        return True

    hotkey = GlobalHotkeyManager(
        app=qt_app,
        register_fn=_failing_register,
        unregister_fn=_track_unregister,
        platform_name="win32",
    )
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=hotkey,
        voice_hotkey_manager=_mock_hotkey(qt_app, ok=False, voice=True),
        enable_voice=False,
        enable_tray=False,
    )
    try:
        assert controller.hotkey_registered is False
        assert controller.hotkey_warning is not None
        assert "Ctrl+Alt+V" in controller.hotkey_warning
        assert "Ctrl+Alt+V" in controller.card.status_bar_label.text()
        assert "Ctrl+Alt+V" in controller.card.chat_history.toPlainText()

        # Also verify exception path degrades cleanly without raising
        exc_hotkey = GlobalHotkeyManager(
            app=qt_app,
            register_fn=lambda *_a: (_ for _ in ()).throw(OSError("Win32 busy")),
            unregister_fn=_track_unregister,
            platform_name="win32",
        )
        assert exc_hotkey.register() is False
        assert exc_hotkey.last_warning is not None
        assert "Win32 busy" in exc_hotkey.last_warning
    finally:
        controller.cleanup()
        assert unregistered["called"] is False


def test_level2_confirm_panel_plain_text_and_one_shot_deep_toggle(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    confirm_calls: list[tuple[str, bool]] = []
    sent_messages: list[tuple[str, bool]] = []

    runtime.submit_local_confirm = (  # type: ignore[method-assign]
        lambda req_id, approved: (confirm_calls.append((req_id, approved)), True)[1]
    )
    runtime.send_message = (  # type: ignore[method-assign]
        lambda text, deep=False: (sent_messages.append((text, deep)), True)[1]
    )

    card = ExpandableCardWindow(identity=runtime.identity, runtime=runtime)
    try:
        prompt = ApprovalPrompt(
            level=2,
            request_id="confirm-html-1",
            tool_name="gmail_send",
            summary="Confirmación local requerida para 'gmail_send'.",
            raw_fields={
                "Para": "user@example.com",
                "Asunto": "<script>alert(1)</script>",
                "Cuerpo": '<a href="http://evil">clic</a>',
            },
            raw_banner='Para: user@example.com\nAsunto: <script>alert(1)</script>\nCuerpo: <a href="http://evil">clic</a>',
        )
        card.show_approval_prompt(prompt)
        assert card.confirm_panel.isHidden() is False
        details = card.confirm_details.toPlainText()
        assert "<script>alert(1)</script>" in details
        assert '<a href="http://evil">clic</a>' in details

        card.approve_confirm_btn.click()
        qt_app.processEvents()
        assert confirm_calls == [("confirm-html-1", True)]
        assert card.confirm_panel.isHidden() is True

        # One-shot /deep toggle resets immediately after sending
        card.deep_toggle.setChecked(True)
        card.prompt_input.setText("Analiza este problema")
        card.send_btn.click()
        qt_app.processEvents()
        assert sent_messages == [("Analiza este problema", True)]
        assert card.deep_toggle.isChecked() is False
    finally:
        card.allow_real_close()
        card.close()
        runtime.shutdown()


def test_bubble_commands_off_on_toggle_and_hotkey_decoupled(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    sent_messages: list[tuple[str, bool]] = []
    runtime.send_message = (  # type: ignore[method-assign]
        lambda text, deep=False: (sent_messages.append((text, deep)), True)[1]
    )

    hotkey = GlobalHotkeyManager(
        app=qt_app,
        register_fn=lambda *_a: True,
        unregister_fn=lambda *_a: True,
        platform_name="win32",
    )
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=hotkey,
        voice_hotkey_manager=_mock_hotkey(qt_app, ok=True, voice=True),
        enable_voice=False,
        enable_tray=False,
    )
    try:
        controller.start()
        controller.toggle_card()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is True
        assert controller.card.isVisible() is True

        # /bubble off hides ONLY the bubble, pauses its timer, and does NOT call the model
        controller.card.prompt_input.setText("/bubble off")
        controller.card.send_btn.click()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is False
        assert controller.bubble._pulse_timer.isActive() is False
        assert controller.card.isVisible() is True
        assert sent_messages == []

        # Ctrl+Alt+V (hotkey.triggered) toggles card closed and open without bringing bubble back
        hotkey.triggered.emit()
        qt_app.processEvents()
        assert controller.card.isVisible() is False
        assert controller.bubble.isVisible() is False

        hotkey.triggered.emit()
        qt_app.processEvents()
        assert controller.card.isVisible() is True
        assert controller.bubble.isVisible() is False

        # /bubble on brings the bubble back locally
        controller.card.prompt_input.setText("/bubble on")
        controller.card.send_btn.click()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is True
        assert controller.bubble._pulse_timer.isActive() is True

        # /bubble toggles off then /bubble show brings back on
        controller.card.prompt_input.setText("/bubble")
        controller.card.send_btn.click()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is False

        controller.card.prompt_input.setText("/bubble show")
        controller.card.send_btn.click()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is True

        # /bubble hide hides again
        controller.card.prompt_input.setText("/bubble hide")
        controller.card.send_btn.click()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is False
        assert sent_messages == []
        assert parse_bubble_command("/bubble bogus") == ("invalid", "bogus")
    finally:
        controller.cleanup()


def test_awaiting_confirm_and_otp_surface_card_when_bubble_and_card_are_hidden(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)
    hotkey = GlobalHotkeyManager(
        app=qt_app,
        register_fn=lambda *_a: True,
        unregister_fn=lambda *_a: True,
        platform_name="win32",
    )
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=hotkey,
        voice_hotkey_manager=_mock_hotkey(qt_app, ok=True, voice=True),
        enable_voice=False,
        enable_tray=False,
        start_hidden=True,
    )
    tray_messages: list[tuple[str, str]] = []

    class _FakeTray:
        def supportsMessages(self) -> bool:  # noqa: N802
            return True

        def showMessage(self, title: str, msg: str, *_args: Any) -> None:  # noqa: N802
            tray_messages.append((title, msg))

        def hide(self) -> None:
            pass

    controller.tray_icon = _FakeTray()  # type: ignore[assignment]
    try:
        controller.start()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is False
        assert controller.card.isVisible() is False

        # awaiting_confirm arrives while both bubble and card are hidden
        confirm_prompt = ApprovalPrompt(
            level=2,
            request_id="confirm-hidden-1",
            tool_name="gmail_send",
            summary="Confirmación local requerida para 'gmail_send'.",
            raw_fields={"Para": "user@example.com", "Asunto": "Hola", "Cuerpo": "Texto"},
            raw_banner="Para: user@example.com",
        )
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.APPROVAL_REQUESTED,
                state=RuntimeState.AWAITING_CONFIRM,
                tainted=False,
                approval_prompt=confirm_prompt,
                request_id=confirm_prompt.request_id,
            )
        )
        qt_app.processEvents()

        assert controller.card.isVisible() is True
        assert controller.card.confirm_panel.isVisible() is True
        assert controller.bubble.isVisible() is False
        assert len(tray_messages) == 1
        assert "gmail_send" in tray_messages[0][1]

        # Hide card again and verify awaiting_otp also surfaces card without leaking OTP
        controller.card.hide()
        qt_app.processEvents()
        assert controller.card.isVisible() is False
        otp_prompt = ApprovalPrompt(
            level=3,
            request_id="otp-hidden-1",
            tool_name="shell_exec",
            summary="Autorización OTP requerida para 'shell_exec'.",
            raw_fields={"Herramienta": "shell_exec", "Comando": "python --version"},
            raw_banner="Comando: python --version",
        )
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.APPROVAL_REQUESTED,
                state=RuntimeState.AWAITING_OTP,
                tainted=False,
                approval_prompt=otp_prompt,
                request_id=otp_prompt.request_id,
            )
        )
        qt_app.processEvents()
        assert controller.card.isVisible() is True
        assert controller.card.otp_panel.isVisible() is True
        assert controller.bubble.isVisible() is False
        assert len(tray_messages) == 2
    finally:
        controller.cleanup()


def test_hidden_cli_flag_starts_with_bubble_hidden(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    assert parse_desktop_args([]).hidden is False
    assert parse_desktop_args(["--hidden"]).hidden is True
    assert parse_desktop_args(["--no-bubble"]).hidden is True

    runtime = _make_runtime(tmp_path)
    hotkey = GlobalHotkeyManager(
        app=qt_app,
        register_fn=lambda *_a: True,
        unregister_fn=lambda *_a: True,
        platform_name="win32",
    )
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=hotkey,
        voice_hotkey_manager=_mock_hotkey(qt_app, ok=True, voice=True),
        enable_voice=False,
        enable_tray=False,
        start_hidden=parse_desktop_args(["--hidden"]).hidden,
    )
    try:
        controller.start()
        qt_app.processEvents()
        assert controller.bubble.isVisible() is False
        assert controller.bubble._pulse_timer.isActive() is False
        assert controller.card.isVisible() is False
    finally:
        controller.cleanup()


def test_slash_command_typo_intercepted_locally_without_calling_model(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    assert detect_slash_command_typo("/briefd") == "/brief"
    assert detect_slash_command_typo("/buble") == "/bubble"
    assert detect_slash_command_typo("/rset") == "/reset"
    assert detect_slash_command_typo("/brief") is None
    assert detect_slash_command_typo("/brief extra arg") is None
    assert detect_slash_command_typo("hola mundo") is None

    runtime = _make_runtime(tmp_path)
    sent_messages: list[tuple[str, bool]] = []
    runtime.send_message = (  # type: ignore[method-assign]
        lambda text, deep=False: (sent_messages.append((text, deep)), True)[1]
    )

    card = ExpandableCardWindow(identity=runtime.identity, runtime=runtime)
    try:
        card.prompt_input.setText("/briefd")
        card.send_btn.click()
        qt_app.processEvents()

        assert sent_messages == []
        assert "¿Quisiste decir /brief?" in card.status_bar_label.text()
        assert "¿Quisiste decir /brief?" in card.chat_history.toPlainText()

        # Normal prompt still routes to runtime.send_message
        card.prompt_input.setText("Hola")
        card.send_btn.click()
        qt_app.processEvents()
        assert sent_messages == [("Hola", False)]
    finally:
        card.allow_real_close()
        card.close()
        runtime.shutdown()


def test_voice_controls_mute_toggle_and_plain_text_transcript_rendering(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    runtime = _make_runtime(tmp_path)

    class _StubVoiceController:
        def __init__(self) -> None:
            self.is_speaking = False
            self.muted = False
            self.toggles = 0
            self.spoken: list[str] = []
            self.stopped = 0

        def toggle_listening(self) -> str:
            self.toggles += 1
            return "listening"

        def set_muted(self, muted: bool) -> None:
            self.muted = muted

        def speak(self, text: str) -> bool:
            if self.muted:
                return False
            self.spoken.append(text)
            return True

        def stop_speaking(self) -> bool:
            self.stopped += 1
            self.is_speaking = False
            return True

        def shutdown(self) -> None:
            pass

    stub_voice = _StubVoiceController()
    controller = DesktopController(
        runtime=runtime,
        app=qt_app,
        hotkey_manager=_mock_hotkey(qt_app, ok=True),
        voice_hotkey_manager=_mock_hotkey(qt_app, ok=False, voice=True),
        voice_controller=stub_voice,  # type: ignore[arg-type]
        enable_tray=False,
    )
    try:
        # Failed voice hotkey registration degrades cleanly without crashing
        assert controller.voice_hotkey_registered is False
        assert controller.voice_hotkey_warning is not None
        assert "Ctrl+Alt+Space" in controller.voice_hotkey_warning

        # Clicking card voice button toggles push-to-talk
        controller.card.voice_btn.click()
        qt_app.processEvents()
        assert stub_voice.toggles == 1

        # Voice button label updates for listening / speaking / idle
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.STATE_CHANGED,
                state=RuntimeState.LISTENING,
                tainted=False,
            )
        )
        assert controller.card.voice_btn.text() == "Enviar voz"

        stub_voice.is_speaking = True
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.STATE_CHANGED,
                state=RuntimeState.SPEAKING,
                tainted=False,
            )
        )
        assert controller.card.voice_btn.text() == "Detener voz"

        # Clicking voice button while speaking stops speech cleanly without opening mic
        toggles_before = stub_voice.toggles
        controller.card.voice_btn.click()
        qt_app.processEvents()
        assert stub_voice.stopped >= 1
        assert stub_voice.toggles == toggles_before

        # Pressing Ctrl+Alt+Space (voice hotkey) while speaking stops TTS & returns to idle without opening mic
        stub_voice.is_speaking = True
        stopped_before = stub_voice.stopped
        controller.voice_hotkey_manager.triggered.emit()  # type: ignore[union-attr]
        qt_app.processEvents()
        assert stub_voice.stopped == stopped_before + 1
        assert stub_voice.toggles == toggles_before
        assert runtime.state is RuntimeState.IDLE

        # Mute toggle silences subsequent assistant speech
        controller.card.mute_tts_toggle.setChecked(True)
        qt_app.processEvents()
        assert stub_voice.muted is True
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.ASSISTANT_MESSAGE,
                state=RuntimeState.IDLE,
                tainted=False,
                text="Respuesta silenciada",
            )
        )
        assert stub_voice.spoken == []

        # Unmute allows spoken reply and approval spoken notice
        controller.card.mute_tts_toggle.setChecked(False)
        qt_app.processEvents()
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.ASSISTANT_MESSAGE,
                state=RuntimeState.IDLE,
                tainted=False,
                text="Respuesta audible",
            )
        )
        assert stub_voice.spoken == ["Respuesta audible"]

        # Transcript event with HTML payload renders strictly as literal plain text
        xss = "<script>alert(1)</script>"
        evil = '<a href="http://evil">clic</a>'
        controller._on_runtime_event(
            RuntimeEvent(
                event_type=RuntimeEventType.TRANSCRIPT,
                state=RuntimeState.IDLE,
                tainted=False,
                text=f"Lee {xss} y {evil}",
            )
        )
        chat_plain = controller.card.chat_history.toPlainText()
        assert xss in chat_plain
        assert evil in chat_plain
    finally:
        controller.cleanup()


def test_orb_compositing_transparent_corners_visible_center_and_radius_hit_testing(
    qt_app: QApplication,
    tmp_path: Path,
) -> None:
    del qt_app
    runtime = _make_runtime(tmp_path)
    orb = FloatingBubbleWidget(runtime.identity)
    try:
        # Must NOT use setMask (preserves smooth antialiased glow edges)
        assert orb.mask().isEmpty() is True

        # Check all 4 corners have alpha == 0 and center stays visible in energetic tainted states
        for state in (
            RuntimeState.IDLE,
            RuntimeState.LISTENING,
            RuntimeState.SPEAKING,
            RuntimeState.THINKING,
            RuntimeState.AWAITING_CONFIRM,
            RuntimeState.AWAITING_OTP,
        ):
            orb.set_runtime_state(state, tainted=True)
            orb.set_audio_level(AudioLevelFrame(rms=0.9, low=0.9, mid=0.9, high=0.9))
            for _ in range(5):
                orb._advance_pulse()

            img = orb.render_orb_image(dpr=1.0)
            w, h = img.width(), img.height()
            corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
            for x, y in corners:
                assert img.pixelColor(x, y).alpha() == 0, (
                    f"Corner ({x}, {y}) was not transparent in state={state}"
                )

            center_alpha = img.pixelColor(w // 2, h // 2).alpha()
            assert center_alpha > 120, f"Center too transparent ({center_alpha}) in state={state}"

        # Radius hit-testing: corner click in transparent padding is ignored; center click fires
        clicks = {"count": 0}
        orb.clicked.connect(lambda: clicks.__setitem__("count", clicks["count"] + 1))

        corner_pt = QPointF(2.0, 2.0)
        assert orb.is_within_hit_radius(corner_pt) is False
        press_out = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            corner_pt,
            corner_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release_out = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            corner_pt,
            corner_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        orb.mousePressEvent(press_out)
        orb.mouseReleaseEvent(release_out)
        assert press_out.isAccepted() is False
        assert clicks["count"] == 0

        center_pt = QPointF(orb.width() / 2.0, orb.height() / 2.0)
        assert orb.is_within_hit_radius(center_pt) is True
        press_in = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            center_pt,
            center_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release_in = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            center_pt,
            center_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        orb.mousePressEvent(press_in)
        orb.mouseReleaseEvent(release_in)
        assert press_in.isAccepted() is True
        assert clicks["count"] == 1
    finally:
        orb.stop_animation()
        orb.close()
        runtime.shutdown()


