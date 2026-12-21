from __future__ import annotations

import argparse
import difflib
import sys
from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QGuiApplication,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.chat_cli import format_startup_reminders, parse_cli_input
from src.config_loader import IdentityConfig
from src.core.brief import BriefReport
from src.core.runtime import (
    ApprovalPrompt,
    AssistantRuntime,
    RuntimeEvent,
    RuntimeEventType,
    RuntimeState,
)
from src.ui.brief_view import BriefReportWidget
from src.ui.hotkey import (
    DEFAULT_HOTKEY_LABEL,
    DEFAULT_HOTKEY_MODIFIERS,
    DEFAULT_VOICE_HOTKEY_ID,
    DEFAULT_VOICE_HOTKEY_LABEL,
    DEFAULT_VOICE_HOTKEY_VK,
    GlobalHotkeyManager,
)
from src.ui.orb_widget import ORB_STATE_PRESETS, OrganicOrbWidget
from src.voice.audio_io import VoiceSessionController, VoiceStateName, create_qt_audio_backends
from src.voice.interfaces import AudioLevelFrame
from src.voice.stt import GeminiAudioSTTProvider
from src.voice.tts import FallbackTTSProvider

# Backwards-compatible alias for the floating orb widget
FloatingBubbleWidget = OrganicOrbWidget

KNOWN_CARD_SLASH_COMMANDS: tuple[str, ...] = (
    "/brief",
    "/deep",
    "/reset",
    "/bubble",
    "/done",
    "/del",
    "/forget",
)
_ALL_RECOGNIZED_SLASH_COMMANDS: frozenset[str] = frozenset(
    (*KNOWN_CARD_SLASH_COMMANDS, "/exit", "/quit")
)

_VOICE_STATE_MAP: dict[VoiceStateName, RuntimeState] = {
    "idle": RuntimeState.IDLE,
    "listening": RuntimeState.LISTENING,
    "speaking": RuntimeState.SPEAKING,
}

_CARD_STYLESHEET = """
QWidget#expandableCard {
    background-color: #111827;
    color: #f3f4f6;
    font-family: "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel#headerTitle {
    color: #f9fafb;
    font-size: 15px;
    font-weight: 700;
}
QLabel#stateBadge {
    background-color: #1f2937;
    color: #93c5fd;
    border: 1px solid #374151;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#taintedBadge {
    background-color: #78350f;
    color: #fef3c7;
    border: 1px solid #f59e0b;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 700;
}
QPlainTextEdit {
    background-color: #0b1120;
    color: #e5e7eb;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 12px;
}
QLineEdit {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 8px;
}
QLineEdit:focus {
    border-color: #38bdf8;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #334155;
}
QPushButton#primaryButton {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#primaryButton:hover {
    background-color: #0369a1;
}
QPushButton#voiceButton {
    background-color: #0f766e;
    border-color: #2dd4bf;
    color: #f0fdfa;
}
QPushButton#voiceButton:hover {
    background-color: #115e59;
}
QPushButton#approveButton {
    background-color: #15803d;
    border-color: #22c55e;
    color: #ffffff;
}
QPushButton#approveButton:hover {
    background-color: #166534;
}
QPushButton#dangerButton {
    background-color: #b91c1c;
    border-color: #f87171;
    color: #ffffff;
}
QPushButton#dangerButton:hover {
    background-color: #991b1b;
}
QFrame#confirmPanel {
    background-color: #1f1a0d;
    border: 1px solid #d97706;
    border-radius: 8px;
}
QFrame#otpPanel {
    background-color: #241016;
    border: 1px solid #f43f5e;
    border-radius: 8px;
}
QFrame#briefSectionCard {
    background-color: #162032;
    border: 1px solid #334155;
    border-radius: 8px;
}
QLabel#briefSectionTitle {
    color: #7dd3fc;
    font-weight: 700;
    font-size: 12px;
}
QLabel#briefMetaLabel, QLabel#briefFooterLabel, QLabel#statusBarLabel {
    color: #cbd5e1;
    font-size: 11px;
}
QLabel#panelTitle {
    color: #fef08a;
    font-weight: 700;
    font-size: 13px;
}
QLabel#otpPanelTitle {
    color: #fecdd3;
    font-weight: 700;
    font-size: 13px;
}
QCheckBox {
    color: #e2e8f0;
    spacing: 6px;
}
QTabWidget::pane {
    border: 1px solid #334155;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 6px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #0f172a;
    color: #38bdf8;
    font-weight: 700;
}
"""


def _make_plain_label(
    text: str = "",
    *,
    object_name: str = "",
    word_wrap: bool = True,
    parent: QWidget | None = None,
) -> QLabel:
    label = QLabel(parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setWordWrap(word_wrap)
    if object_name:
        label.setObjectName(object_name)
    label.setText(text)
    return label


def parse_desktop_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the floating desktop UI."""
    parser = argparse.ArgumentParser(
        prog="python -m src.ui.desktop_app",
        description="Interfaz flotante local con orbe reactivo, tarjeta expandible y voz push-to-talk.",
    )
    parser.add_argument(
        "--hidden",
        "--no-bubble",
        dest="hidden",
        action="store_true",
        help="Inicia directo en la bandeja del sistema sin mostrar la burbuja flotante.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def parse_bubble_command(raw_text: str) -> tuple[str, str] | None:
    """Parse local /bubble visibility commands without invoking the model."""
    stripped = raw_text.strip()
    if not stripped:
        return None
    parts = stripped.split()
    if parts[0].lower() != "/bubble":
        return None
    if len(parts) == 1:
        return "toggle", ""
    sub = parts[1].lower()
    if len(parts) == 2 and sub in {"off", "hide"}:
        return "off", ""
    if len(parts) == 2 and sub in {"on", "show"}:
        return "on", ""
    return "invalid", " ".join(parts[1:])


def detect_slash_command_typo(raw_text: str) -> str | None:
    """Suggest a close known slash command when the user types a single-token typo."""
    stripped = raw_text.strip()
    if not stripped.startswith("/"):
        return None
    tokens = stripped.split()
    if len(tokens) != 1:
        return None
    token = tokens[0].lower()
    if token in _ALL_RECOGNIZED_SLASH_COMMANDS:
        return None
    matches = difflib.get_close_matches(token, KNOWN_CARD_SLASH_COMMANDS, n=1, cutoff=0.6)
    return matches[0] if matches else None


def _build_tray_icon() -> QIcon:
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    halo = QRadialGradient(32, 32, 28)
    halo.setColorAt(0.0, QColor(14, 24, 44, 240))
    halo.setColorAt(0.65, QColor(12, 20, 36, 235))
    halo.setColorAt(1.0, QColor(24, 178, 214, 0))
    painter.setBrush(halo)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(6, 6, 52, 52)

    core = QRadialGradient(32, 32, 20)
    core.setColorAt(0.0, QColor(215, 252, 255, 245))
    core.setColorAt(0.45, QColor(34, 211, 238, 175))
    core.setColorAt(1.0, QColor(56, 78, 178, 0))
    painter.setBrush(core)
    painter.drawEllipse(12, 12, 40, 40)

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(103, 232, 249, 130), 1.4))
    painter.drawEllipse(11, 11, 42, 42)
    painter.end()
    return QIcon(pixmap)


def _format_prompt_details(prompt: ApprovalPrompt) -> str:
    if prompt.raw_banner:
        return prompt.raw_banner.strip()
    lines = [f"{key}: {value}" for key, value in prompt.raw_fields.items()]
    return "\n".join(lines)


def _parse_positive_int(raw: str) -> int | None:
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


class RuntimeQtBridge(QObject):
    """Thread-safe bridge from AssistantRuntime worker callbacks to Qt GUI signals."""

    event_received = Signal(object)

    def __init__(self, runtime: AssistantRuntime, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._runtime = runtime
        self._unsubscribe = runtime.subscribe(self._forward_event)

    def _forward_event(self, event: RuntimeEvent) -> None:
        self.event_received.emit(event)

    def detach(self) -> None:
        self._unsubscribe()


class ExpandableCardWindow(QWidget):
    """Expandable plain-text assistant card with Brief view, voice controls, and Level 2/3 panels."""

    bubble_visibility_requested = Signal(str)
    voice_action_requested = Signal()
    mute_tts_changed = Signal(bool)

    def __init__(
        self,
        *,
        identity: IdentityConfig,
        runtime: AssistantRuntime,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.identity = identity
        self.runtime = runtime
        self._active_confirm_request_id: str | None = None
        self._active_otp_request_id: str | None = None
        self._allow_real_close = False

        self.setObjectName("expandableCard")
        self.setWindowTitle(f"{identity.name} — Asistente Local")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.resize(550, 670)
        self.setMinimumSize(430, 490)
        self.setStyleSheet(_CARD_STYLESHEET)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # Header
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.title_label = _make_plain_label(
            f"{identity.name} ({identity.locale})",
            object_name="headerTitle",
            word_wrap=False,
        )
        self.state_badge = _make_plain_label(
            ORB_STATE_PRESETS[RuntimeState.IDLE].human_label,
            object_name="stateBadge",
            word_wrap=False,
        )
        self.tainted_badge = _make_plain_label(
            "TAINTED · datos externos hasta /reset",
            object_name="taintedBadge",
            word_wrap=False,
        )
        self.tainted_badge.setVisible(bool(runtime.is_tainted))

        header_row.addWidget(self.title_label)
        header_row.addStretch(1)
        header_row.addWidget(self.tainted_badge)
        header_row.addWidget(self.state_badge)
        root.addLayout(header_row)

        # Main workspace tabs (Chat & Structured Brief)
        self.tabs = QTabWidget(self)

        chat_tab = QWidget(self.tabs)
        chat_layout = QVBoxLayout(chat_tab)
        chat_layout.setContentsMargins(6, 6, 6, 6)
        self.chat_history = QPlainTextEdit(chat_tab)
        self.chat_history.setObjectName("chatHistory")
        self.chat_history.setReadOnly(True)
        self.chat_history.setPlaceholderText(
            f"Conversa con {identity.name} por texto o voz, o usa /brief, /deep, /bubble, /reset..."
        )
        chat_layout.addWidget(self.chat_history)
        self.tabs.addTab(chat_tab, "Chat")

        self.brief_widget = BriefReportWidget(self.tabs)
        self.tabs.addTab(self.brief_widget, "Brief")
        root.addWidget(self.tabs, stretch=1)

        # Nivel 2 Approval Panel (awaiting_confirm)
        self.confirm_panel = QFrame(self)
        self.confirm_panel.setObjectName("confirmPanel")
        confirm_layout = QVBoxLayout(self.confirm_panel)
        confirm_layout.setContentsMargins(10, 8, 10, 8)
        confirm_layout.setSpacing(6)

        self.confirm_title = _make_plain_label(
            "Confirmación rápida local (Nivel 2)",
            object_name="panelTitle",
            parent=self.confirm_panel,
        )
        self.confirm_summary = _make_plain_label("", parent=self.confirm_panel)
        self.confirm_details = QPlainTextEdit(self.confirm_panel)
        self.confirm_details.setObjectName("confirmDetails")
        self.confirm_details.setReadOnly(True)
        self.confirm_details.setFixedHeight(145)

        confirm_btn_row = QHBoxLayout()
        self.approve_confirm_btn = QPushButton("Aprobar", self.confirm_panel)
        self.approve_confirm_btn.setObjectName("approveButton")
        self.cancel_confirm_btn = QPushButton("Cancelar", self.confirm_panel)
        self.cancel_confirm_btn.setObjectName("dangerButton")
        self.approve_confirm_btn.clicked.connect(self._on_approve_confirm)
        self.cancel_confirm_btn.clicked.connect(self._on_cancel_confirm)
        confirm_btn_row.addStretch(1)
        confirm_btn_row.addWidget(self.cancel_confirm_btn)
        confirm_btn_row.addWidget(self.approve_confirm_btn)

        confirm_layout.addWidget(self.confirm_title)
        confirm_layout.addWidget(self.confirm_summary)
        confirm_layout.addWidget(self.confirm_details)
        confirm_layout.addLayout(confirm_btn_row)
        self.confirm_panel.setVisible(False)
        root.addWidget(self.confirm_panel)

        # Nivel 3 OTP Panel (awaiting_otp for shell_exec)
        self.otp_panel = QFrame(self)
        self.otp_panel.setObjectName("otpPanel")
        otp_layout = QVBoxLayout(self.otp_panel)
        otp_layout.setContentsMargins(10, 8, 10, 8)
        otp_layout.setSpacing(6)

        self.otp_title = _make_plain_label(
            "Autorización OTP requerida (Nivel 3 — Alto Impacto)",
            object_name="otpPanelTitle",
            parent=self.otp_panel,
        )
        self.otp_hint = _make_plain_label(
            "Ingresa el código temporal entregado fuera de banda (consola/notificador). "
            "El código esperado nunca se muestra en esta tarjeta.",
            parent=self.otp_panel,
        )
        self.otp_feedback = _make_plain_label("", parent=self.otp_panel)
        self.otp_feedback.setVisible(False)

        self.otp_details = QPlainTextEdit(self.otp_panel)
        self.otp_details.setObjectName("otpDetails")
        self.otp_details.setReadOnly(True)
        self.otp_details.setFixedHeight(130)

        otp_input_row = QHBoxLayout()
        self.otp_input = QLineEdit(self.otp_panel)
        self.otp_input.setObjectName("otpInput")
        self.otp_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.otp_input.setPlaceholderText("Código OTP fuera de banda...")
        self.otp_input.returnPressed.connect(self._on_submit_otp)

        self.submit_otp_btn = QPushButton("Enviar código", self.otp_panel)
        self.submit_otp_btn.setObjectName("approveButton")
        self.cancel_otp_btn = QPushButton("Cancelar", self.otp_panel)
        self.cancel_otp_btn.setObjectName("dangerButton")
        self.submit_otp_btn.clicked.connect(self._on_submit_otp)
        self.cancel_otp_btn.clicked.connect(self._on_cancel_otp)

        otp_input_row.addWidget(self.otp_input, stretch=1)
        otp_input_row.addWidget(self.submit_otp_btn)
        otp_input_row.addWidget(self.cancel_otp_btn)

        otp_layout.addWidget(self.otp_title)
        otp_layout.addWidget(self.otp_hint)
        otp_layout.addWidget(self.otp_feedback)
        otp_layout.addWidget(self.otp_details)
        otp_layout.addLayout(otp_input_row)
        self.otp_panel.setVisible(False)
        root.addWidget(self.otp_panel)

        # Action toolbar (including push-to-talk voice button & TTS Mute toggle)
        actions_row = QHBoxLayout()
        actions_row.setSpacing(6)
        self.deep_toggle = QCheckBox("/deep (1 turno)", self)
        self.deep_toggle.setObjectName("deepToggle")
        self.mute_tts_toggle = QCheckBox("Silenciar voz", self)
        self.mute_tts_toggle.setObjectName("muteTtsToggle")
        self.mute_tts_toggle.toggled.connect(self.mute_tts_changed.emit)

        self.voice_btn = QPushButton("Hablar", self)
        self.voice_btn.setObjectName("voiceButton")
        self.voice_btn.clicked.connect(self.voice_action_requested.emit)

        self.brief_btn = QPushButton("/brief", self)
        self.brief_btn.setObjectName("briefButton")
        self.reset_btn = QPushButton("/reset", self)
        self.reset_btn.setObjectName("resetButton")

        self.brief_btn.clicked.connect(self._on_run_brief)
        self.reset_btn.clicked.connect(self._on_reset_session)

        actions_row.addWidget(self.deep_toggle)
        actions_row.addWidget(self.mute_tts_toggle)
        actions_row.addStretch(1)
        actions_row.addWidget(self.voice_btn)
        actions_row.addWidget(self.brief_btn)
        actions_row.addWidget(self.reset_btn)
        root.addLayout(actions_row)

        # Prompt input bar
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.prompt_input = QLineEdit(self)
        self.prompt_input.setObjectName("promptInput")
        self.prompt_input.setPlaceholderText(
            "Escribe un mensaje o comando (/brief, /deep, /bubble, /done <id>)..."
        )
        self.prompt_input.returnPressed.connect(self._on_send_prompt)

        self.send_btn = QPushButton("Enviar", self)
        self.send_btn.setObjectName("primaryButton")
        self.send_btn.clicked.connect(self._on_send_prompt)

        input_row.addWidget(self.prompt_input, stretch=1)
        input_row.addWidget(self.send_btn)
        root.addLayout(input_row)

        # Status / error bar (strictly PlainText)
        self.status_bar_label = _make_plain_label(
            "Listo.",
            object_name="statusBarLabel",
        )
        root.addWidget(self.status_bar_label)

    def allow_real_close(self) -> None:
        self._allow_real_close = True

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._allow_real_close:
            event.accept()
            return
        self.hide()
        event.ignore()

    def append_chat_line(self, line: str) -> None:
        """Append strictly literal plain text to chat history."""
        self.chat_history.appendPlainText(line)

    def set_status_message(self, text: str) -> None:
        self.status_bar_label.setText(text)

    def set_brief_report(self, report: BriefReport) -> None:
        self.brief_widget.set_report(report)
        self.tabs.setCurrentWidget(self.brief_widget)

    def _sync_voice_button_label(self, state: RuntimeState) -> None:
        if state is RuntimeState.LISTENING:
            self.voice_btn.setText("Enviar voz")
        elif state is RuntimeState.SPEAKING:
            self.voice_btn.setText("Detener voz")
        else:
            self.voice_btn.setText("Hablar")

    def show_approval_prompt(self, prompt: ApprovalPrompt) -> None:
        details_text = _format_prompt_details(prompt)
        if prompt.level == 2:
            self._active_confirm_request_id = prompt.request_id
            self.confirm_summary.setText(prompt.summary)
            self.confirm_details.setPlainText(details_text)
            self.confirm_panel.setVisible(True)
            self.otp_panel.setVisible(False)
            self.otp_input.clear()
        else:
            self._active_otp_request_id = prompt.request_id
            self.otp_details.setPlainText(details_text)
            if prompt.last_decision_reason:
                fb = f"Último intento: {prompt.last_decision_reason}"
                if prompt.require_dtmf_fallback:
                    fb += " (usa el código numérico por canal DTMF; el reto no se quemó)"
                self.otp_feedback.setText(fb)
                self.otp_feedback.setVisible(True)
            else:
                self.otp_feedback.clear()
                self.otp_feedback.setVisible(False)
            self.otp_input.clear()
            self.otp_panel.setVisible(True)
            self.confirm_panel.setVisible(False)
            self.otp_input.setFocus()

    def clear_approval_panels(self) -> None:
        self._active_confirm_request_id = None
        self._active_otp_request_id = None
        self.confirm_details.clear()
        self.confirm_panel.setVisible(False)
        self.otp_input.clear()
        self.otp_details.clear()
        self.otp_feedback.clear()
        self.otp_feedback.setVisible(False)
        self.otp_panel.setVisible(False)

    def apply_runtime_event(self, event: RuntimeEvent) -> None:
        """Update all card controls strictly in PlainText from a RuntimeEvent."""
        self.state_badge.setText(ORB_STATE_PRESETS[event.state].human_label)
        self.tainted_badge.setVisible(bool(event.tainted))
        self._sync_voice_button_label(event.state)

        if event.event_type is RuntimeEventType.AUDIO_LEVEL:
            return
        if event.event_type is RuntimeEventType.TRANSCRIPT and event.text is not None:
            self.tabs.setCurrentIndex(0)
            self.append_chat_line(f"Tú (voz)> {event.text}")
            self.set_status_message("Transcripción de voz enviada.")
        elif event.event_type is RuntimeEventType.ASSISTANT_MESSAGE and event.text is not None:
            self.append_chat_line(f"{self.identity.name}> {event.text}\n")
            self.set_status_message("Respuesta recibida.")
        elif event.event_type is RuntimeEventType.BRIEF_READY and event.brief_report is not None:
            self.set_brief_report(event.brief_report)
            self.set_status_message("Brief generado (solo lectura; sesión marcada como tainted).")
        elif event.event_type is RuntimeEventType.APPROVAL_REQUESTED and event.approval_prompt:
            self.show_approval_prompt(event.approval_prompt)
            self.set_status_message(event.approval_prompt.summary)
            self.show()
            self.raise_()
            self.activateWindow()
        elif event.event_type is RuntimeEventType.APPROVAL_RESOLVED:
            self.clear_approval_panels()
            reason = str(event.metadata.get("reason", ""))
            if reason:
                self.set_status_message(f"Aprobación resuelta: {reason}")
        elif event.event_type is RuntimeEventType.TAINT_CHANGED and event.text:
            self.set_status_message(event.text)
        elif event.event_type is RuntimeEventType.VOICE_ERROR and event.error:
            self.set_status_message(event.error)
            self.append_chat_line(f"[Voz] {event.error}\n")
        elif event.event_type is RuntimeEventType.NOTICE and event.text:
            self.set_status_message(event.text)
            if event.metadata.get("action") in {
                "reset_session",
                "mark_reminder_done",
                "delete_reminder",
                "forget_memory",
            }:
                self.append_chat_line(f"[Sistema] {event.text}\n")
        elif event.event_type is RuntimeEventType.ERROR and event.error:
            self.set_status_message(event.error)
            self.append_chat_line(f"[Error] {event.error}\n")

    def _on_send_prompt(self) -> None:
        raw = self.prompt_input.text()
        if not raw.strip():
            return

        self.prompt_input.clear()

        bubble_cmd = parse_bubble_command(raw)
        if bubble_cmd is not None:
            action, bad_arg = bubble_cmd
            if action == "invalid":
                notice = f"Subcomando inválido '{bad_arg}'. Uso: /bubble [on|off|show|hide]"
                self.set_status_message(notice)
                self.append_chat_line(f"[Sistema] {notice}\n")
                return
            self.bubble_visibility_requested.emit(action)
            return

        typo_suggestion = detect_slash_command_typo(raw)
        if typo_suggestion is not None:
            notice = f"Comando desconocido. ¿Quisiste decir {typo_suggestion}?"
            self.set_status_message(notice)
            self.append_chat_line(f"[Sistema] {notice}\n")
            return

        command, payload = parse_cli_input(raw)

        if command == "brief":
            self._on_run_brief()
            return
        if command == "reset":
            self._on_reset_session()
            return
        if command in {"done", "done_empty"}:
            rem_id = _parse_positive_int(payload)
            if rem_id is None:
                self.set_status_message("Uso: /done <id numérico positivo>")
                return
            self.runtime.mark_reminder_done(rem_id)
            return
        if command in {"delete", "delete_empty"}:
            rem_id = _parse_positive_int(payload)
            if rem_id is None:
                self.set_status_message("Uso: /del <id numérico positivo>")
                return
            self.runtime.delete_reminder(rem_id)
            return
        if command in {"forget", "forget_empty"}:
            mem_id = _parse_positive_int(payload)
            if mem_id is None:
                self.set_status_message("Uso: /forget <id numérico positivo>")
                return
            self.runtime.forget_memory(mem_id)
            return
        if command == "deep_empty":
            self.set_status_message("Uso: /deep <mensaje>")
            return

        use_deep = (command == "deep") or self.deep_toggle.isChecked()
        # One-shot /deep toggle automatically resets after submission
        self.deep_toggle.setChecked(False)

        message_text = payload if command == "deep" else raw.strip()
        if not message_text:
            return

        self.tabs.setCurrentIndex(0)
        prefix = "Tú (/deep)>" if use_deep else "Tú>"
        self.append_chat_line(f"{prefix} {message_text}")
        started = self.runtime.send_message(message_text, deep=use_deep)
        if started:
            self.set_status_message(
                "Consultando en modo /deep..." if use_deep else "Consultando..."
            )

    def _on_run_brief(self) -> None:
        self.tabs.setCurrentWidget(self.brief_widget)
        started = self.runtime.run_brief()
        if started:
            self.set_status_message("Generando /brief (solo lectura)...")

    def _on_reset_session(self) -> None:
        started = self.runtime.reset_session()
        if started:
            self.set_status_message("Reiniciando sesión...")

    def _on_approve_confirm(self) -> None:
        req_id = self._active_confirm_request_id
        self.confirm_panel.setVisible(False)
        self._active_confirm_request_id = None
        if req_id is not None:
            self.runtime.submit_local_confirm(req_id, True)

    def _on_cancel_confirm(self) -> None:
        req_id = self._active_confirm_request_id
        self.confirm_panel.setVisible(False)
        self._active_confirm_request_id = None
        if req_id is not None:
            self.runtime.submit_local_confirm(req_id, False)

    def _on_submit_otp(self) -> None:
        req_id = self._active_otp_request_id
        entered_code = self.otp_input.text()
        # Immediately clear OTP QLineEdit before returning to event loop
        self.otp_input.clear()
        self.otp_panel.setVisible(False)
        self._active_otp_request_id = None
        if req_id is not None:
            self.runtime.submit_otp(req_id, entered_code)

    def _on_cancel_otp(self) -> None:
        req_id = self._active_otp_request_id
        # Immediately clear OTP QLineEdit on cancel
        self.otp_input.clear()
        self.otp_panel.setVisible(False)
        self._active_otp_request_id = None
        if req_id is not None:
            self.runtime.submit_otp(req_id, None)


class DesktopController(QObject):
    """Coordinates organic orb, expandable card, tray icon, global hotkeys, voice, and runtime."""

    def __init__(
        self,
        *,
        runtime: AssistantRuntime,
        app: QApplication,
        hotkey_manager: GlobalHotkeyManager | None = None,
        voice_hotkey_manager: GlobalHotkeyManager | None = None,
        voice_controller: VoiceSessionController | None = None,
        enable_voice: bool = True,
        enable_tray: bool = True,
        start_hidden: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.runtime = runtime
        self.app = app
        self.identity = runtime.identity
        self._start_hidden = bool(start_hidden)
        self._cleaned_up = False

        self.bridge = RuntimeQtBridge(runtime, parent=self)
        self.bubble = OrganicOrbWidget(self.identity)
        self.card = ExpandableCardWindow(identity=self.identity, runtime=runtime)

        self.bridge.event_received.connect(self._on_runtime_event)
        self.bubble.clicked.connect(self.toggle_card)
        self.card.bubble_visibility_requested.connect(self._handle_bubble_command)
        self.card.voice_action_requested.connect(self.handle_voice_button)
        self.card.mute_tts_changed.connect(self.set_voice_muted)

        # Primary global hotkey: Ctrl+Alt+V (toggle card)
        self.hotkey_manager = (
            hotkey_manager
            if hotkey_manager is not None
            else GlobalHotkeyManager(app=app, parent=self)
        )
        self.hotkey_manager.triggered.connect(self.toggle_card)
        self.hotkey_registered = self.hotkey_manager.register()
        self.hotkey_warning = self.hotkey_manager.last_warning

        # Secondary global hotkey: Ctrl+Alt+Space (push-to-talk / barge-in)
        self.voice_hotkey_manager: GlobalHotkeyManager | None = None
        self.voice_hotkey_registered: bool = False
        self.voice_hotkey_warning: str | None = None
        if voice_hotkey_manager is not None:
            self.voice_hotkey_manager = voice_hotkey_manager
        elif enable_voice:
            self.voice_hotkey_manager = GlobalHotkeyManager(
                app=app,
                hotkey_id=DEFAULT_VOICE_HOTKEY_ID,
                modifiers=DEFAULT_HOTKEY_MODIFIERS,
                vk=DEFAULT_VOICE_HOTKEY_VK,
                shortcut_label=DEFAULT_VOICE_HOTKEY_LABEL,
                parent=self,
            )
        if self.voice_hotkey_manager is not None:
            self.voice_hotkey_manager.triggered.connect(self.handle_voice_hotkey)
            self.voice_hotkey_registered = self.voice_hotkey_manager.register()
            self.voice_hotkey_warning = self.voice_hotkey_manager.last_warning

        # Bidirectional voice pipeline (strictly optional / graceful degradation)
        self.voice_controller: VoiceSessionController | None = voice_controller
        self.voice_init_warning: str | None = None
        if self.voice_controller is None and enable_voice:
            self._init_default_voice_controller()
        if self.voice_controller is not None:
            self.runtime.register_stop_speaking_hook(self.voice_controller.stop_speaking)

        self.tray_icon: QSystemTrayIcon | None = None
        self.tray_menu: QMenu | None = None
        self.bubble_tray_action: QAction | None = None
        if enable_tray and QSystemTrayIcon.isSystemTrayAvailable():
            self._setup_tray()

        self._show_startup_info()
        self.app.aboutToQuit.connect(self.cleanup)

    def _init_default_voice_controller(self) -> None:
        try:
            capture_backend, playback_backend = create_qt_audio_backends(parent=self)
            stt_provider = GeminiAudioSTTProvider(client=self.runtime.agent.client)
            tts_provider = FallbackTTSProvider()

            def _on_voice_state(state_name: VoiceStateName) -> None:
                self.runtime.set_voice_state(_VOICE_STATE_MAP[state_name])

            def _on_voice_level(frame: AudioLevelFrame) -> None:
                self.runtime.emit_audio_level(
                    frame.rms,
                    frame.low,
                    frame.mid,
                    frame.high,
                )

            def _on_voice_transcript(text: str) -> None:
                use_deep = self.card.deep_toggle.isChecked()
                if use_deep:
                    self.card.deep_toggle.setChecked(False)
                self.runtime.submit_voice_transcript(text, deep=use_deep)

            def _on_voice_error(message: str) -> None:
                self.runtime.emit_voice_error(message)

            self.voice_controller = VoiceSessionController(
                stt_provider=stt_provider,
                tts_provider=tts_provider,
                capture_backend=capture_backend,
                playback_backend=playback_backend,
                locale=self.identity.locale,
                on_state_change=_on_voice_state,
                on_audio_level=_on_voice_level,
                on_transcript=_on_voice_transcript,
                on_error=_on_voice_error,
            )
        except Exception as exc:
            self.voice_controller = None
            self.voice_init_warning = (
                f"Subsistema de voz no disponible ({exc}); continuando en modo texto."
            )

    def _setup_tray(self) -> None:
        icon = _build_tray_icon()
        tray = QSystemTrayIcon(icon, self)
        tray.setToolTip(f"{self.identity.name} — Asistente Local")

        menu = QMenu()
        toggle_action = QAction("Mostrar / Ocultar", menu)
        toggle_action.triggered.connect(self.toggle_card)

        bubble_action = QAction(
            "Mostrar burbuja" if self._start_hidden else "Ocultar burbuja",
            menu,
        )
        bubble_action.triggered.connect(self.toggle_bubble_visibility)

        brief_action = QAction("Ejecutar Brief", menu)
        brief_action.triggered.connect(self.trigger_brief)

        reset_action = QAction("Reset sesión", menu)
        reset_action.triggered.connect(self.runtime.reset_session)

        quit_action = QAction("Salir", menu)
        quit_action.triggered.connect(self.quit_application)

        menu.addAction(toggle_action)
        menu.addAction(bubble_action)
        menu.addAction(brief_action)
        menu.addAction(reset_action)
        menu.addSeparator()
        menu.addAction(quit_action)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()

        self.tray_icon = tray
        self.tray_menu = menu
        self.bubble_tray_action = bubble_action

    def _update_tray_bubble_action(self) -> None:
        if self.bubble_tray_action is not None:
            self.bubble_tray_action.setText(
                "Ocultar burbuja" if self.bubble.isVisible() else "Mostrar burbuja"
            )

    def set_bubble_visible(self, visible: bool, *, announce: bool = True) -> None:
        """Show or hide ONLY the floating orb without affecting card, tray, or hotkeys."""
        if visible:
            self.bubble.show()
            notice = "Burbuja flotante visible."
        else:
            self.bubble.hide()
            notice = (
                f"Burbuja flotante oculta. Usa {self.hotkey_manager.shortcut_label}, "
                "la bandeja del sistema o '/bubble on' para mostrarla."
            )
        self._update_tray_bubble_action()
        if announce:
            self.card.set_status_message(notice)
            self.card.append_chat_line(f"[Sistema] {notice}\n")

    def toggle_bubble_visibility(self, *, announce: bool = True) -> None:
        self.set_bubble_visible(not self.bubble.isVisible(), announce=announce)

    def _handle_bubble_command(self, action: str) -> None:
        if action == "off":
            self.set_bubble_visible(False, announce=True)
        elif action == "on":
            self.set_bubble_visible(True, announce=True)
        elif action == "toggle":
            self.toggle_bubble_visibility(announce=True)

    def set_voice_muted(self, muted: bool) -> None:
        if self.voice_controller is not None:
            self.voice_controller.set_muted(bool(muted))
        if muted:
            self.runtime.stop_speaking()
            self.card.set_status_message("Voz de salida silenciada (Mute).")
        else:
            self.card.set_status_message("Voz de salida activada.")

    def handle_voice_button(self) -> None:
        """Card voice button: stop speaking if speaking; otherwise toggle push-to-talk."""
        if self.runtime.state in {RuntimeState.AWAITING_CONFIRM, RuntimeState.AWAITING_OTP}:
            self.card.set_status_message(
                "Resuelve primero la aprobación pendiente en pantalla."
            )
            return
        if self.voice_controller is None:
            self.runtime.emit_voice_error(
                self.voice_init_warning or "El subsistema de voz no está disponible."
            )
            return
        if self.voice_controller.is_speaking or self.runtime.state is RuntimeState.SPEAKING:
            self.runtime.stop_speaking()
            self.card.set_status_message("Reproducción de voz detenida.")
            return
        self.voice_controller.toggle_listening()

    def handle_voice_hotkey(self) -> None:
        """Global push-to-talk hotkey (Ctrl+Alt+Space): toggle listen or barge-in if speaking."""
        if self.runtime.state in {RuntimeState.AWAITING_CONFIRM, RuntimeState.AWAITING_OTP}:
            self.card.set_status_message(
                "Resuelve primero la aprobación pendiente en pantalla."
            )
            return
        if self.voice_controller is None:
            self.runtime.emit_voice_error(
                self.voice_init_warning or "El subsistema de voz no está disponible."
            )
            return
        self.voice_controller.toggle_listening()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in {
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        }:
            self.toggle_card()

    def _show_startup_info(self) -> None:
        notices: list[str] = []
        if self._start_hidden:
            notices.append("Iniciado en bandeja (burbuja oculta)")
        if self.hotkey_registered:
            notices.append(f"Atajo global: {self.hotkey_manager.shortcut_label}")
        elif self.hotkey_warning:
            notices.append(self.hotkey_warning)

        if self.voice_hotkey_registered and self.voice_hotkey_manager is not None:
            notices.append(f"Voz: {self.voice_hotkey_manager.shortcut_label}")
        elif self.voice_hotkey_warning:
            notices.append(self.voice_hotkey_warning)

        if self.voice_init_warning:
            notices.append(self.voice_init_warning)

        for warning in self.runtime.startup_warnings:
            notices.append(warning)

        reminders = self.runtime.list_startup_reminders()
        reminder_text = format_startup_reminders(reminders)
        if reminder_text:
            self.card.append_chat_line(f"{reminder_text}\n")

        if notices:
            joined = " | ".join(notices)
            self.card.set_status_message(joined)
            if self.hotkey_warning:
                self.card.append_chat_line(f"[Aviso] {self.hotkey_warning}\n")
            if self.voice_hotkey_warning:
                self.card.append_chat_line(f"[Aviso] {self.voice_hotkey_warning}\n")
            if self.voice_init_warning:
                self.card.append_chat_line(f"[Aviso] {self.voice_init_warning}\n")
            for warning in self.runtime.startup_warnings:
                self.card.append_chat_line(f"[Aviso] {warning}\n")

    def start(self) -> None:
        if self._start_hidden:
            self.bubble.hide()
        else:
            self.bubble.show()
        self._update_tray_bubble_action()

    def position_card_near_bubble(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geom = screen.availableGeometry()
        if self.bubble.isVisible():
            bubble_geom = self.bubble.frameGeometry()
            target_x = bubble_geom.right() - self.card.width()
            target_y = bubble_geom.top() - self.card.height() - 12
        else:
            target_x = geom.right() - self.card.width() - 24
            target_y = geom.bottom() - self.card.height() - 24
        clamped_x = max(geom.left() + 8, min(target_x, geom.right() - self.card.width() - 8))
        clamped_y = max(geom.top() + 8, min(target_y, geom.bottom() - self.card.height() - 8))
        self.card.move(clamped_x, clamped_y)

    def toggle_card(self) -> None:
        """Toggle ONLY the expandable card without forcing a hidden bubble to reappear."""
        if self.card.isVisible():
            self.card.hide()
        else:
            self.position_card_near_bubble()
            self.card.show()
            self.card.raise_()
            self.card.activateWindow()
            self.card.prompt_input.setFocus()

    def trigger_brief(self) -> None:
        if not self.card.isVisible():
            self.position_card_near_bubble()
            self.card.show()
        self.card.raise_()
        self.card.activateWindow()
        self.card.tabs.setCurrentWidget(self.card.brief_widget)
        self.runtime.run_brief()

    def _on_runtime_event(self, event: RuntimeEvent) -> None:
        # Fast-path audio envelope streaming straight into the organic orb
        if event.event_type is RuntimeEventType.AUDIO_LEVEL:
            if event.audio_level is not None:
                self.bubble.set_audio_level(event.audio_level)
            return

        self.bubble.set_runtime_state(event.state, tainted=event.tainted)

        needs_approval_surface = (
            event.event_type is RuntimeEventType.APPROVAL_REQUESTED
            or event.state in {RuntimeState.AWAITING_CONFIRM, RuntimeState.AWAITING_OTP}
        )
        was_both_hidden = (not self.card.isVisible()) and (not self.bubble.isVisible())

        if needs_approval_surface and not self.card.isVisible():
            self.position_card_near_bubble()

        self.card.apply_runtime_event(event)

        if needs_approval_surface and not self.card.isVisible():
            self.card.show()
            self.card.raise_()
            self.card.activateWindow()

        if (
            needs_approval_surface
            and was_both_hidden
            and self.tray_icon is not None
            and self.tray_icon.supportsMessages()
        ):
            summary = (
                event.approval_prompt.summary
                if event.approval_prompt is not None
                else "Se requiere tu aprobación para continuar."
            )
            self.tray_icon.showMessage(
                f"{self.identity.name} — Aprobación requerida",
                summary,
                QSystemTrayIcon.MessageIcon.Warning,
                5000,
            )

        # Spoken feedback (strictly sanitized; never reads OTPs or secrets; respects Mute)
        if self.voice_controller is not None:
            if event.event_type is RuntimeEventType.ASSISTANT_MESSAGE and event.text:
                raw_agent_ms = event.metadata.get("agent_ms")
                agent_ms = int(raw_agent_ms) if isinstance(raw_agent_ms, (int, float)) else None
                try:
                    self.voice_controller.speak(event.text, agent_ms=agent_ms)
                except TypeError:
                    self.voice_controller.speak(event.text)
            elif event.event_type is RuntimeEventType.APPROVAL_REQUESTED:
                spoken_cue = event.metadata.get("spoken_notice")
                if isinstance(spoken_cue, str) and spoken_cue.strip():
                    self.voice_controller.speak(spoken_cue)

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True

        self.hotkey_manager.unregister()
        if self.voice_hotkey_manager is not None:
            self.voice_hotkey_manager.unregister()
        self.bridge.detach()
        self.bubble.stop_animation()
        self.card.clear_approval_panels()
        self.runtime.register_stop_speaking_hook(None)
        if self.voice_controller is not None:
            self.voice_controller.shutdown()
        self.runtime.shutdown()

        if self.tray_icon is not None:
            self.tray_icon.hide()
        self.card.allow_real_close()
        self.card.close()
        self.bubble.close()

    def quit_application(self) -> None:
        self.cleanup()
        self.app.quit()


def run_desktop_app(argv: Sequence[str] | None = None) -> int:
    args = parse_desktop_args(argv)

    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)

    try:
        runtime = AssistantRuntime.from_default_config()
    except Exception as exc:
        print(f"Error al iniciar la interfaz de escritorio: {exc}", file=sys.stderr)
        return 1

    controller = DesktopController(
        runtime=runtime,
        app=app,
        start_hidden=bool(args.hidden),
    )
    controller.start()
    mode_msg = (
        "iniciada en bandeja (burbuja oculta)" if args.hidden else "orbe flotante iniciado"
    )
    voice_hk = (
        DEFAULT_VOICE_HOTKEY_LABEL if controller.voice_hotkey_registered else "no disponible"
    )
    print(
        f"[{runtime.identity.name}] Interfaz de escritorio: {mode_msg} "
        f"(tarjeta: {DEFAULT_HOTKEY_LABEL if controller.hotkey_registered else 'no disponible'} | "
        f"voz: {voice_hk}). "
        "Mantén esta terminal abierta si deseas ver códigos OTP fuera de banda para shell_exec.",
        file=sys.stderr,
        flush=True,
    )
    return int(app.exec())


def main(argv: Sequence[str] | None = None) -> None:
    raise SystemExit(run_desktop_app(argv))


if __name__ == "__main__":
    main()
