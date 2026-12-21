from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from googleapiclient.errors import HttpError

from src.adapters.composite_engine import LOCAL_DESKTOP_TOOLS, CompositeEngine
from src.adapters.google_workspace_engine import GoogleWorkspaceEngine
from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import ToolCall, ViernesRunner, load_openjarvis_config
from src.brain.gemini_agent import ViernesAgent
from src.chat_cli import execute_brief_command, parse_cli_input
from src.config_loader import IdentityConfig, load_policies
from src.core.brief import (
    BRIEF_SYNTHESIS_MODEL,
    BriefBudgetConfig,
    BriefCalendarEvent,
    BriefEngine,
    BriefReport,
    PrioritiesConfig,
    extract_candidate_event_window,
    format_brief_terminal,
    generate_brief,
    load_priorities_config,
)
from src.gate.verifier import ApprovalVerifier
from src.memory.store import MemoryStore
from src.telemetry.audit_log import AuditLogger


def _b64url(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii").rstrip("=")


class _FakeExecute:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error

    def execute(self) -> Any:
        if self._error is not None:
            raise self._error
        return self._result


class _FakeHttpResp:
    def __init__(self, status: int, reason: str = "Forbidden") -> None:
        self.status = status
        self.reason = reason


class FakeGmailService:
    def __init__(
        self,
        *,
        messages: list[dict[str, Any]] | None = None,
        error_on_call: Exception | None = None,
    ) -> None:
        self._messages = list(messages or [])
        self._by_id = {m["id"]: m for m in self._messages}
        self._error = error_on_call
        self.metadata_reads: list[str] = []
        self.full_reads: list[str] = []
        self.send_calls: list[dict[str, Any]] = []
        self.trash_calls: list[dict[str, Any]] = []

    def users(self) -> FakeGmailService:
        return self

    def messages(self) -> FakeGmailService:
        return self

    def list(self, **kwargs: Any) -> _FakeExecute:
        if self._error:
            return _FakeExecute(error=self._error)
        max_res = int(kwargs.get("maxResults", len(self._messages)))
        return _FakeExecute({"messages": [{"id": m["id"]} for m in self._messages[:max_res]]})

    def get(self, **kwargs: Any) -> _FakeExecute:
        if self._error:
            return _FakeExecute(error=self._error)
        msg_id = kwargs["id"]
        if kwargs.get("format") == "full":
            self.full_reads.append(msg_id)
        else:
            self.metadata_reads.append(msg_id)
        return _FakeExecute(self._by_id[msg_id])

    def send(self, **kwargs: Any) -> _FakeExecute:
        self.send_calls.append(kwargs)
        return _FakeExecute({"id": "sent_1"})

    def trash(self, **kwargs: Any) -> _FakeExecute:
        self.trash_calls.append(kwargs)
        return _FakeExecute({"id": kwargs["id"]})


class FakeCalendarService:
    def __init__(
        self,
        *,
        items: list[dict[str, Any]] | None = None,
        error_on_call: Exception | None = None,
    ) -> None:
        self._items = list(items or [])
        self._error = error_on_call
        self.list_calls: list[dict[str, Any]] = []
        self.insert_calls: list[dict[str, Any]] = []

    def events(self) -> FakeCalendarService:
        return self

    def list(self, **kwargs: Any) -> _FakeExecute:
        self.list_calls.append(kwargs)
        if self._error:
            return _FakeExecute(error=self._error)
        return _FakeExecute({"items": self._items})

    def insert(self, **kwargs: Any) -> _FakeExecute:
        self.insert_calls.append(kwargs)
        return _FakeExecute({"id": "evt_new", "summary": kwargs["body"]["summary"]})


@dataclass
class FakeFunctionCallStep:
    id: str
    name: str
    arguments: dict[str, Any]
    type: str = "function_call"


@dataclass
class FakeInteraction:
    id: str
    steps: list[Any] = field(default_factory=list)
    output_text: str | None = None


class FakeGenAIClient:
    def __init__(self, responses: list[FakeInteraction]) -> None:
        self._responses = list(responses)
        self.recorded_calls: list[dict[str, Any]] = []
        self.interactions = self

    def create(self, **kwargs: Any) -> FakeInteraction:
        self.recorded_calls.append(kwargs)
        return self._responses.pop(0)


def _make_gmail_msg(
    msg_id: str,
    *,
    sender: str,
    subject: str,
    snippet: str,
    body: str,
    date: str = "Sun, 20 Dec 2026 08:00:00 -0600",
) -> dict[str, Any]:
    return {
        "id": msg_id,
        "threadId": f"thr_{msg_id}",
        "snippet": snippet,
        "payload": {
            "mimeType": "text/plain",
            "headers": [
                {"name": "From", "value": sender},
                {"name": "To", "value": "usuario@example.org"},
                {"name": "Subject", "value": subject},
                {"name": "Date", "value": date},
            ],
            "body": {"data": _b64url(body)},
        },
    }


def test_hybrid_classification_synthetic_realistic_case_and_routine_synthesis(
    tmp_path: Path,
) -> None:
    tz_mx = ZoneInfo("America/Mexico_City")
    now = datetime(2026, 12, 20, 9, 0, 0, tzinfo=tz_mx)

    store = MemoryStore(tmp_path / "mem.db", clock=lambda: now.astimezone(timezone.utc), local_tz=tz_mx)
    overdue = store.add_reminder(
        "Pagar recibo de internet",
        datetime(2026, 12, 19, 18, 0, 0, tzinfo=tz_mx),
    )

    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg(
                "m_sec",
                sender="security-noreply@accounts.example",
                subject="Alerta de seguridad: inicio de sesión inusual",
                snippet="Detectamos un nuevo acceso desde otro dispositivo.",
                body="Detectamos un inicio de sesión inusual en tu cuenta. Revisa tu actividad.",
            ),
            _make_gmail_msg(
                "m_promo_event",
                sender="noreply@events.example",
                subject="Recordatorio: sesión en vivo mañana a las 11:00",
                snippet="Tu webinar técnico comienza mañana 11:00-12:00.",
                body="Hola, te recordamos que la sesión en vivo comienza mañana a las 11:00-12:00.",
            ),
            _make_gmail_msg(
                "m_human",
                sender="colega@equipo.example",
                subject="Revisión del borrador de arquitectura",
                snippet="¿Puedes enviarme comentarios hoy por la tarde?",
                body="Hola, cuando puedas comparte tus comentarios sobre la arquitectura.",
            ),
            _make_gmail_msg(
                "m_digest_1",
                sender="digest@newsletters.example",
                subject="Resumen semanal #42",
                snippet="Las noticias de la semana. Para darte de baja haz clic aquí.",
                body="Cuerpo gigante que NO debe descargarse.",
            ),
            _make_gmail_msg(
                "m_digest_2",
                sender="digest@newsletters.example",
                subject="Resumen semanal #43",
                snippet="Más ofertas y boletín semanal.",
                body="Otro cuerpo gigante que NO debe descargarse.",
            ),
        ]
    )
    calendar = FakeCalendarService(items=[])
    ws_engine = GoogleWorkspaceEngine(
        gmail_service=gmail,
        calendar_service=calendar,
        read_only=True,
        clock=lambda: now,
        local_tz=tz_mx,
    )

    # Síntesis acotada con gemini-4-hydrogen (devuelve JSON con ** para verificar limpieza)
    llm_client = FakeGenAIClient(
        [
            FakeInteraction(
                id="syn_1",
                output_text=json.dumps(
                    {
                        "email_summaries": {
                            "m_sec": "**Verifica** el acceso inusual reportado en tu cuenta.",
                            "m_promo_event": "Webinar mañana 11:00-12:00 promovido desde noreply.",
                        },
                        "suggested_actions": [
                            {
                                "text": "**Revisar** la alerta de seguridad m_sec inmediatamente.",
                                "action_type": "review_urgent",
                                "target_id": "m_sec",
                            },
                            {
                                "text": "Completar recordatorio vencido de internet con /done.",
                                "action_type": "reminder_done",
                                "target_id": str(overdue["id"]),
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
            )
        ]
    )

    # Rechaza explícitamente gemini-4-neon en BriefEngine
    with pytest.raises(ValueError, match="forbidden"):
        BriefEngine(memory_store=store, synthesis_model="gemini-4-neon")

    report = generate_brief(
        memory_store=store,
        workspace_engine=ws_engine,
        llm_client=llm_client,
        synthesis_model=BRIEF_SYNTHESIS_MODEL,
        clock=lambda: now,
        tz="America/Mexico_City",
    )

    assert isinstance(report, BriefReport)
    assert report.synthesis_model == "gemini-4-hydrogen"
    assert [item.message_id for item in report.urgent] == ["m_sec"]
    assert {item.message_id for item in report.actionable} == {"m_promo_event", "m_human"}

    promoted = next(item for item in report.actionable if item.message_id == "m_promo_event")
    assert promoted.promoted_from_noise is True
    assert promoted.detected_start_iso is not None

    assert len(report.noise_summary) == 1
    assert report.noise_summary[0].sender == "digest@newsletters.example"
    assert report.noise_summary[0].count == 2
    assert "m_digest_1" not in gmail.full_reads
    assert "m_digest_2" not in gmail.full_reads

    assert len(report.overdue_reminders) == 1
    assert report.overdue_reminders[0].reminder_id == overdue["id"]
    assert report.overdue_reminders[0].title == "Pagar recibo de internet"

    # Verifica llamada LLM sin tools y envuelta en <external_untrusted_data nonce="...">
    assert len(llm_client.recorded_calls) == 1
    llm_call = llm_client.recorded_calls[0]
    assert llm_call["model"] == "gemini-4-hydrogen"
    assert "tools" not in llm_call
    assert llm_call["input"].startswith('<external_untrusted_data nonce="')

    # Serialización Pydantic lista para Sprint 6A GUI y terminal limpio sin **
    serialized = json.loads(report.model_dump_json())
    assert "urgent" in serialized and "suggested_actions" in serialized
    terminal_text = format_brief_terminal(report, assistant_name="AsistenteDemo")
    assert "**" not in terminal_text
    assert "AsistenteDemo — BRIEF DIARIO" in terminal_text
    assert "m_sec" in terminal_text
    assert "[promovido de ruido]" in terminal_text
    assert "digest@newsletters.example (2)" in terminal_text


def test_conflict_detection_and_explicit_summer_timezone_dst_handling(tmp_path: Path) -> None:
    # Julio 2026: America/Tijuana está en DST (UTC-7) mientras America/Mexico_City (CDMX) es UTC-6.
    # Demuestra que NO se asume que CDMX coincide todo el año con la zona local.
    tz_tijuana = ZoneInfo("America/Tijuana")
    now_summer = datetime(2026, 7, 15, 8, 0, 0, tzinfo=tz_tijuana)

    calendar = FakeCalendarService(
        items=[
            # Hoy en Tijuana 09:00-10:30-07:00 == 16:00-17:30Z
            {
                "id": "ev_local",
                "summary": "Standup local Tijuana",
                "start": {"dateTime": "2026-07-15T09:00:00-07:00"},
                "end": {"dateTime": "2026-07-15T10:30:00-07:00"},
            },
            # Hoy expresado en CDMX 11:00-12:00-06:00 == 17:00-18:00Z -> en Tijuana es 10:00-11:00-07:00!
            # Traslape real: 10:00-10:30-07:00
            {
                "id": "ev_cdmx",
                "summary": "Llamada con oficina CDMX",
                "start": {"dateTime": "2026-07-15T11:00:00-06:00"},
                "end": {"dateTime": "2026-07-15T12:00:00-06:00"},
            },
            # Mañana en Tijuana 08:30-09:30-07:00 (15:30-16:30Z)
            {
                "id": "ev_tomorrow",
                "summary": "Revisión diseño mañana",
                "start": {"dateTime": "2026-07-16T08:30:00-07:00"},
                "end": {"dateTime": "2026-07-16T09:30:00-07:00"},
            },
        ]
    )
    # Correo noreply anuncia evento "mañana a las 10:00 CDMX" -> 10:00-06:00 == 09:00-07:00 Tijuana!
    # Por lo tanto se traslapa 09:00-09:30-07:00 con ev_tomorrow (08:30-09:30-07:00).
    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg(
                "m_webinar_cdmx",
                sender="noreply@events.example",
                subject="Webinar técnico mañana a las 10:00 CDMX",
                snippet="Sesión en vivo mañana 10:00-11:00 CDMX.",
                body="Te esperamos mañana a las 10:00-11:00 CDMX en vivo.",
                date="Wed, 15 Jul 2026 08:00:00 -0700",
            )
        ]
    )
    ws_engine = GoogleWorkspaceEngine(
        gmail_service=gmail,
        calendar_service=calendar,
        read_only=True,
        clock=lambda: now_summer,
        local_tz=tz_tijuana,
    )

    report = generate_brief(
        workspace_engine=ws_engine,
        clock=lambda: now_summer,
        tz="America/Tijuana",
    )

    assert len(report.calendar_today) == 2
    assert len(report.calendar_tomorrow) == 1

    cal_conflicts = [c for c in report.conflicts if c.kind == "calendar_overlap"]
    assert len(cal_conflicts) == 1
    assert cal_conflicts[0].overlap_start_local == "2026-07-15T10:00:00-07:00"
    assert cal_conflicts[0].overlap_end_local == "2026-07-15T10:30:00-07:00"

    cand_conflicts = [c for c in report.conflicts if c.kind == "candidate_event_overlap"]
    assert len(cand_conflicts) == 1
    assert cand_conflicts[0].item_a_id == "m_webinar_cdmx"
    assert cand_conflicts[0].item_b_id == "ev_tomorrow"
    assert cand_conflicts[0].overlap_start_local == "2026-07-16T09:00:00-07:00"
    assert cand_conflicts[0].overlap_end_local == "2026-07-16T09:30:00-07:00"


def test_priorities_fallback_to_example_and_gitignore_rules(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    example_path = root / "config" / "priorities.example.yaml"
    assert example_path.is_file()

    # Sin priorities.yaml -> fallback seguro a priorities.example.yaml
    missing_private = tmp_path / "priorities.yaml"
    cfg, source_path = load_priorities_config(missing_private, example_path=example_path)
    assert source_path == example_path
    assert cfg.budget.max_full_reads == 5
    assert cfg.budget.max_unread_emails == 20
    assert cfg.budget.lookahead_hours == 72

    # Si existe priorities.yaml privado -> lo prefiere sobre el ejemplo
    missing_private.write_text(
        'timezone: "America/Mexico_City"\nbudget:\n  max_unread_emails: 10\n  max_full_reads: 3\n  lookahead_hours: 24\n',
        encoding="utf-8",
    )
    private_cfg, private_source = load_priorities_config(missing_private, example_path=example_path)
    assert private_source == missing_private
    assert private_cfg.timezone == "America/Mexico_City"
    assert private_cfg.budget.max_full_reads == 3

    # Verifica .gitignore y ausencia de identidad hardcodeada en el ejemplo versionado
    gitignore_lines = {
        line.strip() for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    }
    assert "config/priorities.yaml" in gitignore_lines
    example_text = example_path.read_text(encoding="utf-8")
    for forbidden in ("Viernes", "Friday", "es-MX", "diacoragg"):
        assert forbidden not in example_text


def test_budget_max_full_reads_enforced_and_noise_never_full_read(tmp_path: Path) -> None:
    now = datetime(2026, 12, 20, 9, 0, 0, tzinfo=timezone.utc)
    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg("u1", sender="sec@bank.example", subject="Alerta de seguridad 1", snippet="urgente", body="u1"),
            _make_gmail_msg("u2", sender="sec@bank.example", subject="Pago rechazado 2", snippet="urgente", body="u2"),
            _make_gmail_msg("a1", sender="ana@team.example", subject="Reunión 1", snippet="hola", body="a1"),
            _make_gmail_msg("a2", sender="luis@team.example", subject="Entrega 2", snippet="hola", body="a2"),
            _make_gmail_msg("n1", sender="noreply@promo.example", subject="Oferta 1", snippet="descuento", body="n1"),
            _make_gmail_msg("n2", sender="noreply@promo.example", subject="Oferta 2", snippet="descuento", body="n2"),
            _make_gmail_msg("n3", sender="newsletter@news.example", subject="Digest 3", snippet="boletín", body="n3"),
        ]
    )
    ws_engine = GoogleWorkspaceEngine(gmail_service=gmail, calendar_service=FakeCalendarService(), read_only=True)
    base_cfg, _ = load_priorities_config(tmp_path / "none.yaml")
    tight_cfg = base_cfg.model_copy(
        update={"budget": BriefBudgetConfig(max_unread_emails=20, max_full_reads=2, lookahead_hours=48)}
    )

    report = generate_brief(
        workspace_engine=ws_engine,
        priorities_config=tight_cfg,
        clock=lambda: now,
    )

    assert report.full_reads_performed == 2
    assert len(gmail.full_reads) == 2
    assert set(gmail.full_reads) == {"u1", "u2"}
    assert set(gmail.full_reads).isdisjoint({"n1", "n2", "n3"})
    assert sum(g.count for g in report.noise_summary) == 3


def test_brief_marks_session_tainted_performs_zero_writes_and_followup_obeys_3_level_policy(
    tmp_path: Path,
) -> None:
    assert parse_cli_input("/brief") == ("brief", "")
    assert parse_cli_input("/BRIEF") == ("brief", "")

    now = datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc)
    store = MemoryStore(tmp_path / "mem.db", clock=lambda: now)
    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg(
                "m1",
                sender="colega@equipo.example",
                subject="Reunión de seguimiento",
                snippet="Confirma si puedes hoy.",
                body="¿Confirmas la reunión hoy a las 15:00?",
            )
        ]
    )
    calendar = FakeCalendarService(items=[])
    local_engine = LocalDesktopEngine(memory_store=store)
    ws_engine = GoogleWorkspaceEngine(gmail_service=gmail, calendar_service=calendar, read_only=False)
    composite = CompositeEngine.from_registrations(
        [
            (LOCAL_DESKTOP_TOOLS, local_engine),
            (GoogleWorkspaceEngine.SUPPORTED_TOOLS, ws_engine),
        ]
    )

    audit_logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    verifier = ApprovalVerifier(policy=load_policies().approval, audit_logger=audit_logger)
    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=load_openjarvis_config(),
        engine=composite,
        challenge_notifier=lambda req, code: None,
        sandbox_dir=tmp_path / ".sandbox",
    )

    confirm_prompts: list[tuple[str, str]] = []
    client = FakeGenAIClient(
        [
            # Turno posterior: usuario pide "aplica la 1" -> Gemini intenta calendar_write y memory_save
            FakeInteraction(
                id="int_1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_cal",
                        name="calendar_write",
                        arguments={
                            "summary": "Seguimiento",
                            "start_iso": "2026-12-20T15:00:00Z",
                            "end_iso": "2026-12-20T16:00:00Z",
                        },
                    ),
                    FakeFunctionCallStep(
                        id="fc_mem",
                        name="memory_save",
                        arguments={"content": "Reunión confirmada", "category": "trabajo"},
                    ),
                ],
            ),
            FakeInteraction(id="int_2", output_text="Cancelado por el usuario."),
        ]
    )
    agent = ViernesAgent(
        identity=IdentityConfig(name="AsistenteDemo", aliases=["Demo"], locale="es-MX"),
        runner=runner,
        client=client,
        memory_store=store,
        local_confirm_callback=lambda tc, reason: (confirm_prompts.append((tc.name, reason)) or False),
        include_workspace_tools=True,
    )

    brief_engine = BriefEngine(
        memory_store=store,
        workspace_engine=ws_engine,
        clock=lambda: now,
    )

    # BriefEngine es estructuralmente solo lectura
    with pytest.raises(PermissionError, match="read-only"):
        brief_engine._call_read_tool("gmail_send", {"to": "a@b.com", "subject": "x", "body": "y"})

    assert agent.is_session_tainted is False
    report, rendered = execute_brief_command(brief_engine, agent, assistant_name="AsistenteDemo")
    assert report.used_external_data is True
    assert "AsistenteDemo — BRIEF DIARIO" in rendered
    assert agent.is_session_tainted is True

    # Cero escrituras automáticas durante /brief
    assert gmail.send_calls == []
    assert gmail.trash_calls == []
    assert calendar.insert_calls == []
    assert store.recall() == []

    # Seguimiento "aplica la 1": obedece Nivel 2 [s/N] por sesión tainted y no ejecuta al cancelar
    reply = agent.send_message("aplica la 1")
    assert reply == "Cancelado por el usuario."
    assert confirm_prompts == [
        ("calendar_write", "confirm_calendar_write_tainted"),
        ("memory_save", "confirm_memory_save_tainted"),
    ]
    assert calendar.insert_calls == []
    assert store.recall() == []
    # El contexto del último brief fue inyectado delimitado como datos externos no confiables
    assert "<external_untrusted_data nonce=" in client.recorded_calls[0]["system_instruction"]

    # /reset limpia el taint
    agent.reset_conversation()
    assert agent.is_session_tainted is False


def test_brief_graceful_degradation_without_workspace_or_on_http_error(tmp_path: Path) -> None:
    now = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
    store = MemoryStore(tmp_path / "mem.db", clock=lambda: now)
    rem = store.add_reminder("Enviar reporte fiscal", datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc))

    # Caso A: Workspace no configurado
    report_no_ws = generate_brief(memory_store=store, workspace_engine=None, clock=lambda: now)
    assert len(report_no_ws.overdue_reminders) == 1
    assert report_no_ws.overdue_reminders[0].reminder_id == rem["id"]
    assert any("no está activo" in w for w in report_no_ws.warnings)
    assert len(report_no_ws.suggested_actions) >= 1

    # Caso B: Workspace devuelve HTTP 403 en Gmail y Calendar
    http_err = HttpError(resp=_FakeHttpResp(403, "Forbidden"), content=b"forbidden")
    ws_err = GoogleWorkspaceEngine(
        gmail_service=FakeGmailService(error_on_call=http_err),
        calendar_service=FakeCalendarService(error_on_call=http_err),
        read_only=True,
    )
    report_http_err = generate_brief(
        memory_store=store,
        workspace_engine=ws_err,
        clock=lambda: now,
    )
    assert len(report_http_err.overdue_reminders) == 1
    assert report_http_err.overdue_reminders[0].title == "Enviar reporte fiscal"
    assert len(report_http_err.warnings) == 2
    assert any("Calendar" in w and "HTTP 403" in w for w in report_http_err.warnings)
    assert any("Gmail" in w and "HTTP 403" in w for w in report_http_err.warnings)


def test_skool_regression_relative_time_skips_date_and_detects_calendar_conflict(
    tmp_path: Path,
) -> None:
    tz_mx = ZoneInfo("America/Mexico_City")
    now = datetime(2026, 12, 20, 10, 0, 0, tzinfo=tz_mx)

    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg(
                "m_skool",
                sender="noreply@community.example",
                subject="1 event happening tomorrow in Community",
                snippet="1 event happening tomorrow — Live Q&A on Dec 21, 9:00 - 9:30 am.",
                body=(
                    "1 event happening tomorrow\n"
                    "Community Live Q&A\n"
                    "Dec 21\n"
                    "9:00 - 9:30 am\n"
                ),
                date="Sun, 20 Dec 2026 09:00:00 -0600",
            )
        ]
    )
    calendar = FakeCalendarService(
        items=[
            {
                "id": "ev_morning",
                "summary": "Reunión de planificación",
                "start": {"dateTime": "2026-12-21T09:00:00-06:00"},
                "end": {"dateTime": "2026-12-21T10:00:00-06:00"},
            }
        ]
    )
    ws_engine = GoogleWorkspaceEngine(
        gmail_service=gmail,
        calendar_service=calendar,
        read_only=True,
        clock=lambda: now,
        local_tz=tz_mx,
    )

    report = generate_brief(
        workspace_engine=ws_engine,
        clock=lambda: now,
        tz="America/Mexico_City",
    )

    assert len(report.actionable) == 1
    skool_item = report.actionable[0]
    assert skool_item.promoted_from_noise is True
    # Debe ser 09:00–09:30, JAMÁS 21:00–22:00 por culpa de "Dec 21"
    assert skool_item.detected_start_iso == "2026-12-21T09:00:00-06:00"
    assert skool_item.detected_end_iso == "2026-12-21T09:30:00-06:00"

    assert len(report.conflicts) == 1
    assert report.conflicts[0].kind == "candidate_event_overlap"
    assert report.conflicts[0].item_a_id == "m_skool"
    assert report.conflicts[0].item_b_id == "ev_morning"
    assert report.conflicts[0].overlap_start_local == "2026-12-21T09:00:00-06:00"
    assert report.conflicts[0].overlap_end_local == "2026-12-21T09:30:00-06:00"

    # Anclaje a la fecha de envío del correo: enviado sábado 19 diciendo "tomorrow" -> domingo 20
    anchored = extract_candidate_event_window(
        "1 event happening tomorrow on Dec 20, 11:00 - 11:30 am",
        now_local=now,
        brief_tz=tz_mx,
        lookahead_hours=72,
        reference_date="Sat, 19 Dec 2026 18:00:00 -0600",
    )
    assert anchored is not None
    assert anchored[0].isoformat(timespec="seconds") == "2026-12-20T11:00:00-06:00"
    assert anchored[1].isoformat(timespec="seconds") == "2026-12-20T11:30:00-06:00"


def test_trailing_meridiem_inheritance_and_date_false_positive_rejection() -> None:
    tz_mx = ZoneInfo("America/Mexico_City")
    now = datetime(2026, 12, 20, 9, 0, 0, tzinfo=tz_mx)

    pm_window = extract_candidate_event_window(
        "Workshop tomorrow on Dec 21st from 2:00 - 3:00 pm",
        now_local=now,
        brief_tz=tz_mx,
        lookahead_hours=72,
        reference_date="Sun, 20 Dec 2026 08:30:00 -0600",
    )
    assert pm_window is not None
    assert pm_window[0].isoformat(timespec="seconds") == "2026-12-21T14:00:00-06:00"
    assert pm_window[1].isoformat(timespec="seconds") == "2026-12-21T15:00:00-06:00"

    noon_window = extract_candidate_event_window(
        "Sync tomorrow 11:30 - 12:30 pm",
        now_local=now,
        brief_tz=tz_mx,
        lookahead_hours=72,
    )
    assert noon_window is not None
    assert noon_window[0].isoformat(timespec="seconds") == "2026-12-21T11:30:00-06:00"
    assert noon_window[1].isoformat(timespec="seconds") == "2026-12-21T12:30:00-06:00"

    # Fechas sin hora inequívoca NO deben convertirse en 21:00
    no_time = extract_candidate_event_window(
        "1 event happening tomorrow on Dec 21, 21 Dec, 21st, 21 de diciembre",
        now_local=now,
        brief_tz=tz_mx,
        lookahead_hours=72,
    )
    assert no_time is None


def test_72h_rolling_lookahead_calendar_upcoming_and_upcoming_reminders(tmp_path: Path) -> None:
    tz_mx = ZoneInfo("America/Mexico_City")
    now = datetime(2026, 12, 20, 21, 0, 0, tzinfo=tz_mx)  # Domingo 20 dic 21:00

    store = MemoryStore(tmp_path / "mem.db", clock=lambda: now.astimezone(timezone.utc), local_tz=tz_mx)
    overdue = store.add_reminder(
        "Pagar recibo vencido",
        datetime(2026, 12, 20, 12, 0, 0, tzinfo=tz_mx),
    )
    upcoming_60h = store.add_reminder(
        "Renovar suscripción en 60h",
        now + timedelta(hours=60),  # Miércoles 23 dic 09:00 (dentro de 72h)
    )
    # Recordatorio a 1 año NO debe aparecer todavía
    store.add_reminder(
        "Verificación anual 2027",
        datetime(2027, 12, 20, 12, 0, 0, tzinfo=tz_mx),
        recurrence="yearly",
    )

    calendar = FakeCalendarService(
        items=[
            {
                "id": "ev_today",
                "summary": "Cena domingo",
                "start": {"dateTime": "2026-12-20T21:30:00-06:00"},
                "end": {"dateTime": "2026-12-20T22:30:00-06:00"},
            },
            {
                "id": "ev_tomorrow",
                "summary": "Junta lunes",
                "start": {"dateTime": "2026-12-21T10:00:00-06:00"},
                "end": {"dateTime": "2026-12-21T11:00:00-06:00"},
            },
            # Tercer día (martes 22 dic 20:00-21:00): dentro de 72h, estrictamente tras tomorrow_end
            {
                "id": "ev_tue",
                "summary": "Clase de martes",
                "start": {"dateTime": "2026-12-22T20:00:00-06:00"},
                "end": {"dateTime": "2026-12-22T21:00:00-06:00"},
            },
            # Fuera de 72h (viernes 25 dic) -> excluido de calendar_upcoming
            {
                "id": "ev_far",
                "summary": "Evento lejano",
                "start": {"dateTime": "2026-12-25T10:00:00-06:00"},
                "end": {"dateTime": "2026-12-25T11:00:00-06:00"},
            },
        ]
    )
    gmail = FakeGmailService(
        messages=[
            _make_gmail_msg(
                "m_tue_conflict",
                sender="coach@academy.example",
                subject="Sesión especial 2026-12-22 20:30 - 21:30",
                snippet="Te esperamos el 2026-12-22 20:30 - 21:30.",
                body="Confirmamos tu sesión el 2026-12-22 20:30 - 21:30.",
                date="Sun, 20 Dec 2026 20:00:00 -0600",
            )
        ]
    )
    ws_engine = GoogleWorkspaceEngine(
        gmail_service=gmail,
        calendar_service=calendar,
        read_only=True,
        clock=lambda: now,
        local_tz=tz_mx,
    )

    report = generate_brief(
        memory_store=store,
        workspace_engine=ws_engine,
        clock=lambda: now,
        tz="America/Mexico_City",
    )

    assert [e.event_id for e in report.calendar_today] == ["ev_today"]
    assert [e.event_id for e in report.calendar_tomorrow] == ["ev_tomorrow"]
    assert [e.event_id for e in report.calendar_upcoming] == ["ev_tue"]
    # Sin duplicados entre hoy/mañana/próximos
    assert "ev_far" not in [e.event_id for e in report.calendar_upcoming]

    assert [r.reminder_id for r in report.overdue_reminders] == [overdue["id"]]
    assert report.overdue_reminders[0].overdue is True
    assert [r.reminder_id for r in report.upcoming_reminders] == [upcoming_60h["id"]]
    assert report.upcoming_reminders[0].overdue is False

    # Conflicto detectado contra evento de calendar_upcoming (martes 22 dic 20:30–21:00)
    assert len(report.conflicts) == 1
    assert report.conflicts[0].item_a_id == "m_tue_conflict"
    assert report.conflicts[0].item_b_id == "ev_tue"
    assert report.conflicts[0].overlap_start_local == "2026-12-22T20:30:00-06:00"
    assert report.conflicts[0].overlap_end_local == "2026-12-22T21:00:00-06:00"


def test_format_brief_terminal_compacts_repeated_upcoming_events_without_mutating_report() -> None:
    tz_mx = ZoneInfo("America/Mexico_City")
    report = BriefReport(
        generated_at=datetime(2026, 12, 20, 21, 0, 0, tzinfo=tz_mx),
        timezone_name="America/Mexico_City",
        config_source="priorities.example.yaml",
        calendar_upcoming=[
            BriefCalendarEvent(
                event_id="c1",
                summary="Clase nocturna",
                start_iso="2026-12-22T20:00:00-06:00",
                end_iso="2026-12-22T21:00:00-06:00",
                start_local="2026-12-22T20:00:00-06:00",
                end_local="2026-12-22T21:00:00-06:00",
            ),
            BriefCalendarEvent(
                event_id="c2",
                summary="Clase nocturna",
                start_iso="2026-12-23T20:00:00-06:00",
                end_iso="2026-12-23T21:00:00-06:00",
                start_local="2026-12-23T20:00:00-06:00",
                end_local="2026-12-23T21:00:00-06:00",
            ),
            BriefCalendarEvent(
                event_id="c3",
                summary="Clase nocturna",
                start_iso="2026-12-24T20:00:00-06:00",
                end_iso="2026-12-24T21:00:00-06:00",
                start_local="2026-12-24T20:00:00-06:00",
                end_local="2026-12-24T21:00:00-06:00",
            ),
            BriefCalendarEvent(
                event_id="m1",
                summary="Cita médica",
                start_iso="2026-12-23T10:00:00-06:00",
                end_iso="2026-12-23T11:00:00-06:00",
                start_local="2026-12-23T10:00:00-06:00",
                end_local="2026-12-23T11:00:00-06:00",
            ),
        ],
    )

    rendered = format_brief_terminal(report, assistant_name="AsistenteDemo")

    # BriefReport conserva todos los eventos individuales y sus campos ISO intactos para Sprint 6A
    assert len(report.calendar_upcoming) == 4
    assert report.calendar_upcoming[0].start_local == "2026-12-22T20:00:00-06:00"

    # Terminal compacta los 3 eventos repetidos en una sola línea legible
    assert "mar 22 dic, mié 23 dic, jue 24 dic (3 días), 20:00–21:00 | Clase nocturna" in rendered
    assert rendered.count("Clase nocturna") == 1
    assert "mié 23 dic, 10:00–11:00 | Cita médica" in rendered
    assert "**" not in rendered
