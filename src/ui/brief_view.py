from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.core.brief import (
    BriefReport,
    _format_compact_upcoming_events,
    _format_human_instant,
    _format_human_range,
)


def _plain_label(text: str, *, object_name: str = "", parent: QWidget | None = None) -> QLabel:
    label = QLabel(parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setWordWrap(True)
    if object_name:
        label.setObjectName(object_name)
    label.setText(text)
    return label


def _build_section_text_map(report: BriefReport) -> list[tuple[str, str, str]]:
    """Build structured (key, heading, plain_body) entries directly from BriefReport."""
    sections: list[tuple[str, str, str]] = []

    if report.warnings:
        warn_lines = [f"! {warn}" for warn in report.warnings]
        sections.append(("warnings", f"Avisos ({len(report.warnings)})", "\n".join(warn_lines)))

    # 1. Urgent
    if report.urgent:
        urgent_lines: list[str] = []
        for item in report.urgent:
            urgent_lines.append(f"- [{item.message_id}] {item.subject} | De: {item.sender}")
            summary = item.summary or item.snippet
            if summary:
                urgent_lines.append(f"  Resumen: {summary}")
        urgent_body = "\n".join(urgent_lines)
    else:
        urgent_body = "(sin elementos urgentes)"
    sections.append(("urgent", f"1. Urgente ({len(report.urgent)})", urgent_body))

    # 2. Actionable
    if report.actionable:
        act_lines: list[str] = []
        for item in report.actionable:
            promo = " [promovido de ruido]" if item.promoted_from_noise else ""
            act_lines.append(f"- [{item.message_id}] {item.subject}{promo} | De: {item.sender}")
            if item.detected_start_iso and item.detected_end_iso:
                detected = _format_human_range(item.detected_start_iso, item.detected_end_iso)
                act_lines.append(f"  Horario detectado: {detected}")
            summary = item.summary or item.snippet
            if summary:
                act_lines.append(f"  Resumen: {summary}")
        act_body = "\n".join(act_lines)
    else:
        act_body = "(sin correos accionables)"
    sections.append(("actionable", f"2. Accionable ({len(report.actionable)})", act_body))

    # 3. Overdue reminders
    if report.overdue_reminders:
        overdue_lines = [
            f"- #{rem.reminder_id}: {rem.title} "
            f"(vencía: {_format_human_instant(rem.due_at_local)})"
            f"{f' [{rem.recurrence}]' if rem.recurrence else ''}"
            for rem in report.overdue_reminders
        ]
        overdue_body = "\n".join(overdue_lines)
    else:
        overdue_body = "(sin recordatorios vencidos)"
    sections.append(
        (
            "overdue_reminders",
            f"3. Recordatorios vencidos ({len(report.overdue_reminders)})",
            overdue_body,
        )
    )

    # 4. Upcoming reminders
    if report.upcoming_reminders:
        upcoming_rem_lines = [
            f"- #{rem.reminder_id}: {rem.title} "
            f"(vence: {_format_human_instant(rem.due_at_local)})"
            f"{f' [{rem.recurrence}]' if rem.recurrence else ''}"
            for rem in report.upcoming_reminders
        ]
        upcoming_rem_body = "\n".join(upcoming_rem_lines)
    else:
        upcoming_rem_body = "(sin recordatorios próximos en ventana)"
    sections.append(
        (
            "upcoming_reminders",
            f"4. Recordatorios próximos ({len(report.upcoming_reminders)})",
            upcoming_rem_body,
        )
    )

    # 5. Calendar today
    if report.calendar_today:
        today_lines = [
            f"- {_format_human_range(ev.start_local, ev.end_local, all_day=ev.all_day)} | "
            f"{ev.summary}{f' @ {ev.location}' if ev.location else ''}"
            for ev in report.calendar_today
        ]
        today_body = "\n".join(today_lines)
    else:
        today_body = "(sin eventos hoy)"
    sections.append(("calendar_today", f"5. Agenda hoy ({len(report.calendar_today)})", today_body))

    # 6. Calendar tomorrow
    if report.calendar_tomorrow:
        tomorrow_lines = [
            f"- {_format_human_range(ev.start_local, ev.end_local, all_day=ev.all_day)} | "
            f"{ev.summary}{f' @ {ev.location}' if ev.location else ''}"
            for ev in report.calendar_tomorrow
        ]
        tomorrow_body = "\n".join(tomorrow_lines)
    else:
        tomorrow_body = "(sin eventos mañana)"
    sections.append(
        (
            "calendar_tomorrow",
            f"6. Agenda mañana ({len(report.calendar_tomorrow)})",
            tomorrow_body,
        )
    )

    # 7. Calendar upcoming (compacted like terminal without mutating BriefReport)
    compact_lines = [line.lstrip() for line in _format_compact_upcoming_events(report.calendar_upcoming)]
    sections.append(
        (
            "calendar_upcoming",
            f"7. Agenda próximos ({len(report.calendar_upcoming)})",
            "\n".join(compact_lines),
        )
    )

    # 8. Conflicts
    if report.conflicts:
        conflict_lines = [f"! {conflict.description}" for conflict in report.conflicts]
        conflict_body = "\n".join(conflict_lines)
    else:
        conflict_body = "(sin traslapes detectados)"
    sections.append(("conflicts", f"8. Conflictos ({len(report.conflicts)})", conflict_body))

    # 9. Compacted noise
    total_noise = sum(group.count for group in report.noise_summary)
    if report.noise_summary:
        noise_lines = [
            f"- {group.sender} ({group.count}): {'; '.join(group.sample_subjects)}"
            for group in report.noise_summary
        ]
        noise_body = "\n".join(noise_lines)
    else:
        noise_body = "(sin ruido)"
    sections.append(
        (
            "noise_summary",
            f"9. Ruido compactado ({total_noise} correos / {len(report.noise_summary)} remitentes)",
            noise_body,
        )
    )

    # 10. Suggested actions (read-only proposals, never auto-executed)
    if report.suggested_actions:
        sug_lines = [f"{act.index}. {act.text}" for act in report.suggested_actions]
        sug_body = "\n".join(sug_lines)
    else:
        sug_body = "(sin acciones sugeridas)"
    sections.append(
        (
            "suggested_actions",
            f"10. Acciones sugeridas ({len(report.suggested_actions)}) — solo lectura",
            sug_body,
        )
    )

    return sections


class BriefReportWidget(QScrollArea):
    """Structured BriefReport viewer enforcing strict literal PlainText anti-spoofing."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)

        self._container = QWidget(self)
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(8)
        self.setWidget(self._container)

        self.section_editors: dict[str, QPlainTextEdit] = {}
        self.header_label = _plain_label(
            "Presiona '/brief' para generar tu resumen diario (solo lectura).",
            object_name="briefMetaLabel",
        )
        self._layout.addWidget(self.header_label)
        self._layout.addStretch(1)
        self._current_report: BriefReport | None = None

    @property
    def current_report(self) -> BriefReport | None:
        return self._current_report

    def clear_report(self) -> None:
        self._current_report = None
        self.section_editors.clear()
        self._reset_layout()
        self.header_label = _plain_label(
            "Presiona '/brief' para generar tu resumen diario (solo lectura).",
            object_name="briefMetaLabel",
        )
        self._layout.addWidget(self.header_label)
        self._layout.addStretch(1)

    def _reset_layout(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def set_report(self, report: BriefReport) -> None:
        """Render every BriefReport field strictly via PlainText / setPlainText."""
        self._current_report = report
        self.section_editors.clear()
        self._reset_layout()

        generated_label = _format_human_instant(report.generated_at.isoformat(timespec="seconds"))
        meta_parts = [
            f"Generado: {generated_label} ({report.timezone_name})",
            f"Rúbrica: {report.config_source}",
            f"Lecturas completas: {report.full_reads_performed}",
        ]
        if report.synthesis_model:
            meta_parts.append(f"Síntesis: {report.synthesis_model}")

        self.header_label = _plain_label(" | ".join(meta_parts), object_name="briefMetaLabel")
        self._layout.addWidget(self.header_label)

        for key, heading, body in _build_section_text_map(report):
            card = QFrame(self._container)
            card.setObjectName("briefSectionCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 8, 10, 8)
            card_layout.setSpacing(4)

            title_lbl = _plain_label(heading, object_name="briefSectionTitle", parent=card)
            card_layout.addWidget(title_lbl)

            editor = QPlainTextEdit(card)
            editor.setObjectName(f"briefSection_{key}")
            editor.setReadOnly(True)
            editor.setPlainText(body)
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
            line_count = max(1, min(10, body.count("\n") + 1))
            editor.setFixedHeight(max(36, line_count * 20 + 16))
            card_layout.addWidget(editor)

            self.section_editors[key] = editor
            self._layout.addWidget(card)

        footer = _plain_label(
            "Solo lectura: ninguna acción se ejecuta automáticamente. "
            "Para aplicar una sugerencia, escríbela en Chat y pasará por la política de 3 niveles.",
            object_name="briefFooterLabel",
        )
        self._layout.addWidget(footer)
        self._layout.addStretch(1)

    def all_plain_text(self) -> str:
        """Return concatenated plain text of all rendered brief sections."""
        parts = [self.header_label.text()]
        for editor in self.section_editors.values():
            parts.append(editor.toPlainText())
        return "\n".join(parts)
