from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.adapters.local_engine import LocalDesktopEngine
from src.adapters.openjarvis_runner import ToolCall, ViernesRunner, load_openjarvis_config
from src.brain.gemini_agent import ViernesAgent
from src.chat_cli import format_approval_banner, parse_cli_input
from src.config_loader import IdentityConfig, load_policies
from src.gate.models import ApprovalChannel, ApprovalRequest, Decision
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger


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


class FakeInteractionsResource:
    def __init__(self, responses: list[FakeInteraction]) -> None:
        self._responses = list(responses)
        self.recorded_calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeInteraction:
        self.recorded_calls.append(kwargs)
        assert self._responses, "FakeInteractionsResource ran out of scripted responses."
        return self._responses.pop(0)


class FakeGenAIClient:
    def __init__(self, responses: list[FakeInteraction]) -> None:
        self.interactions = FakeInteractionsResource(responses)


def _wrong_code(valid_code: str) -> str:
    return "000000" if valid_code != "000000" else "999999"


def _make_test_stack(
    tmp_path: Path,
    *,
    responses: list[FakeInteraction],
    identity: IdentityConfig | None = None,
    approval_callback: Any = None,
) -> dict[str, Any]:
    policies = load_policies()
    oj_config = load_openjarvis_config()
    test_identity = identity or IdentityConfig(
        name="AsistenteDemo",
        aliases=["DemoA", "DemoB"],
        locale="es-MX",
    )

    log_path = tmp_path / "audit.jsonl"
    sandbox_dir = tmp_path / ".sandbox"
    opened_urls: list[str] = []
    captured_paths: list[Path] = []
    shell_commands: list[str] = []
    delivered_otps: dict[str, str] = {}

    def fake_capture(target_path: Path) -> dict[str, int]:
        target_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        captured_paths.append(target_path)
        return {"width": 1280, "height": 720, "bytes": target_path.stat().st_size}

    def fake_shell(command: str, cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
        shell_commands.append(command)
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="Python 3.14.7\n",
            stderr="",
        )

    def notifier(request: ApprovalRequest, plain_code: str) -> None:
        delivered_otps[request.id] = plain_code

    audit_logger = AuditLogger(log_path=log_path)
    verifier = ApprovalVerifier(policy=policies.approval, audit_logger=audit_logger)
    engine = LocalDesktopEngine(
        url_opener=lambda url: (opened_urls.append(url) or True),
        screenshot_capturer=fake_capture,
        command_runner=fake_shell,
    )
    runner = ViernesRunner(
        verifier=verifier,
        audit_logger=audit_logger,
        config=oj_config,
        engine=engine,
        challenge_notifier=notifier,
        sandbox_dir=sandbox_dir,
    )
    client = FakeGenAIClient(responses)
    agent = ViernesAgent(
        identity=test_identity,
        runner=runner,
        client=client,
        model="gemini-4-hydrogen",
        deep_model="gemini-4-neon",
        approval_callback=approval_callback,
    )

    return {
        "agent": agent,
        "client": client,
        "runner": runner,
        "log_path": log_path,
        "opened_urls": opened_urls,
        "captured_paths": captured_paths,
        "shell_commands": shell_commands,
        "delivered_otps": delivered_otps,
    }


def test_system_instruction_is_built_from_identity_config_without_hardcoding(tmp_path: Path) -> None:
    custom_identity = IdentityConfig(
        name="AsistentePrueba",
        aliases=["PruebaUno", "PruebaDos"],
        locale="es-ES",
    )
    stack = _make_test_stack(
        tmp_path,
        responses=[FakeInteraction(id="int_1", output_text="Hola, listo para ayudar.")],
        identity=custom_identity,
    )

    reply = stack["agent"].send_message("Hola")

    assert reply == "Hola, listo para ayudar."
    call = stack["client"].interactions.recorded_calls[0]
    assert "AsistentePrueba" in call["system_instruction"]
    assert "PruebaUno" in call["system_instruction"]
    assert "es-ES" in call["system_instruction"]
    assert "Viernes" not in call["system_instruction"]


def test_low_impact_tools_execute_without_challenge(tmp_path: Path) -> None:
    approval_invocations: list[ToolCall] = []

    def unexpected_approval(
        tool_call: ToolCall,
        request: ApprovalRequest,
        last_decision: Decision | None,
    ) -> None:
        approval_invocations.append(tool_call)
        return None

    stack = _make_test_stack(
        tmp_path,
        responses=[
            FakeInteraction(
                id="int_1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_1",
                        name="browser_open_url",
                        arguments={"url": "https://www.youtube.com"},
                    ),
                    FakeFunctionCallStep(
                        id="fc_2",
                        name="screen_capture_local",
                        arguments={"filename": "escritorio.png"},
                    ),
                ],
            ),
            FakeInteraction(
                id="int_2",
                output_text="Abrí YouTube y guardé tu captura en el sandbox.",
            ),
        ],
        approval_callback=unexpected_approval,
    )

    reply = stack["agent"].send_message("Ábreme YouTube y toma una captura")

    assert reply == "Abrí YouTube y guardé tu captura en el sandbox."
    assert stack["opened_urls"] == ["https://www.youtube.com"]
    assert len(stack["captured_paths"]) == 1
    assert stack["captured_paths"][0].name == "escritorio.png"
    assert stack["delivered_otps"] == {}
    assert approval_invocations == []


def test_shell_exec_blocks_until_approved_supports_dtmf_fallback_and_never_leaks_otp(
    tmp_path: Path,
) -> None:
    observed_prompts: list[tuple[ToolCall, Decision | None]] = []
    delivered_ref: dict[str, str] = {}
    prompt_step = {"count": 0}

    def approval_callback(
        tool_call: ToolCall,
        request: ApprovalRequest,
        last_decision: Decision | None,
    ) -> tuple[ApprovalChannel, str, float | None]:
        observed_prompts.append((tool_call, last_decision))
        plain_code = delivered_ref[request.id]
        prompt_step["count"] += 1
        if prompt_step["count"] == 1:
            return ApprovalChannel.VOICE, plain_code, 0.50
        return ApprovalChannel.DTMF, plain_code, None

    stack = _make_test_stack(
        tmp_path,
        responses=[
            FakeInteraction(
                id="int_1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_shell",
                        name="shell_exec",
                        arguments={"command": "python --version"},
                    )
                ],
            ),
            FakeInteraction(
                id="int_2",
                output_text="Tu versión instalada es Python 3.14.7.",
            ),
        ],
        approval_callback=approval_callback,
    )
    delivered_ref = stack["delivered_otps"]

    reply = stack["agent"].send_message("Muéstrame la versión de python en terminal")

    assert reply == "Tu versión instalada es Python 3.14.7."
    assert stack["shell_commands"] == ["python --version"]
    assert len(observed_prompts) == 2
    assert observed_prompts[0][0].name == "shell_exec"
    assert observed_prompts[0][0].args == {"command": "python --version"}
    assert observed_prompts[0][1] is None
    assert observed_prompts[1][1] is not None
    assert observed_prompts[1][1].require_dtmf_fallback is True

    assert len(stack["delivered_otps"]) == 1
    otp = next(iter(stack["delivered_otps"].values()))

    all_gemini_payloads = json.dumps(stack["client"].interactions.recorded_calls, ensure_ascii=False)
    assert otp not in all_gemini_payloads
    assert "Python 3.14.7" in all_gemini_payloads

    audit_raw = stack["log_path"].read_text(encoding="utf-8")
    assert otp not in audit_raw
    audit_entries = [json.loads(line) for line in audit_raw.splitlines() if line.strip()]
    assert len(audit_entries) == 2
    assert audit_entries[0]["reason"] == "low_stt_confidence"
    assert audit_entries[1]["approved"] is True
    assert audit_entries[1]["channel"] == "dtmf"


def test_shell_exec_not_executed_when_cancelled_or_denied_and_otp_never_leaks(
    tmp_path: Path,
) -> None:
    stack_cancel = _make_test_stack(
        tmp_path / "cancel_case",
        responses=[
            FakeInteraction(
                id="int_c1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_c1",
                        name="shell_exec",
                        arguments={"command": "whoami"},
                    )
                ],
            ),
            FakeInteraction(id="int_c2", output_text="Entendido, comando cancelado."),
        ],
        approval_callback=lambda tool_call, req, last: None,
    )

    reply_cancel = stack_cancel["agent"].send_message("Ejecuta whoami")
    assert reply_cancel == "Entendido, comando cancelado."
    assert stack_cancel["shell_commands"] == []
    otp_cancel = next(iter(stack_cancel["delivered_otps"].values()))
    payloads_cancel = json.dumps(stack_cancel["client"].interactions.recorded_calls)
    assert otp_cancel not in payloads_cancel
    cancel_result_payload = json.loads(
        stack_cancel["client"].interactions.recorded_calls[1]["input"][0]["result"][0]["text"]
    )
    assert cancel_result_payload["status"] == "CANCELLED"
    assert cancel_result_payload["executed"] is False

    delivered_deny: dict[str, str] = {}

    def always_wrong_code(
        tool_call: ToolCall,
        request: ApprovalRequest,
        last_decision: Decision | None,
    ) -> tuple[ApprovalChannel, str, float | None]:
        return ApprovalChannel.DTMF, _wrong_code(delivered_deny[request.id]), None

    stack_deny = _make_test_stack(
        tmp_path / "deny_case",
        responses=[
            FakeInteraction(
                id="int_d1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_d1",
                        name="shell_exec",
                        arguments={"command": "dir"},
                    )
                ],
            ),
            FakeInteraction(id="int_d2", output_text="La ejecución fue denegada."),
        ],
        approval_callback=always_wrong_code,
    )
    delivered_deny = stack_deny["delivered_otps"]

    reply_deny = stack_deny["agent"].send_message("Ejecuta dir")
    assert reply_deny == "La ejecución fue denegada."
    assert stack_deny["shell_commands"] == []
    otp_deny = next(iter(stack_deny["delivered_otps"].values()))
    bad_deny = _wrong_code(otp_deny)
    payloads_deny = json.dumps(stack_deny["client"].interactions.recorded_calls)
    assert otp_deny not in payloads_deny
    assert bad_deny not in payloads_deny
    deny_result_payload = json.loads(
        stack_deny["client"].interactions.recorded_calls[1]["input"][0]["result"][0]["text"]
    )
    assert deny_result_payload["status"] == "DENIED"
    assert deny_result_payload["executed"] is False


def test_deep_mode_routes_single_turn_without_dragging_normal_history(tmp_path: Path) -> None:
    stack = _make_test_stack(
        tmp_path,
        responses=[
            FakeInteraction(id="int_norm_1", output_text="Respuesta normal 1."),
            FakeInteraction(
                id="int_deep_1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_deep",
                        name="browser_open_url",
                        arguments={"url": "https://docs.python.org"},
                    )
                ],
            ),
            FakeInteraction(id="int_deep_2", output_text="Análisis profundo listo."),
            FakeInteraction(id="int_norm_2", output_text="Continuando conversación normal."),
        ],
    )

    reply1 = stack["agent"].send_message("Hola en modo normal")
    reply_deep = stack["agent"].send_message("Analiza la arquitectura y abre docs", use_deep=True)
    reply2 = stack["agent"].send_message("Sigamos donde nos quedamos")

    assert reply1 == "Respuesta normal 1."
    assert reply_deep == "Análisis profundo listo."
    assert reply2 == "Continuando conversación normal."

    calls = stack["client"].interactions.recorded_calls
    assert len(calls) == 4

    # Turno 1 normal: gemini-4-hydrogen sin previous_interaction_id
    assert calls[0]["model"] == "gemini-4-hydrogen"
    assert "previous_interaction_id" not in calls[0]

    # Turno 2 /deep (ronda 1): gemini-4-neon SIN arrastrar int_norm_1
    assert calls[1]["model"] == "gemini-4-neon"
    assert "previous_interaction_id" not in calls[1]

    # Turno 2 /deep (ronda 2 con function_result): encadena solo dentro del turno profundo
    assert calls[2]["model"] == "gemini-4-neon"
    assert calls[2]["previous_interaction_id"] == "int_deep_1"

    # Turno 3 normal: vuelve a gemini-4-hydrogen y conserva cadena normal int_norm_1
    assert calls[3]["model"] == "gemini-4-hydrogen"
    assert calls[3]["previous_interaction_id"] == "int_norm_1"


def test_invalid_tool_args_from_gemini_return_error_without_crashing(tmp_path: Path) -> None:
    stack = _make_test_stack(
        tmp_path,
        responses=[
            FakeInteraction(
                id="int_1",
                steps=[
                    FakeFunctionCallStep(
                        id="fc_bad_url",
                        name="browser_open_url",
                        arguments={"url": "javascript:alert(1)"},
                    )
                ],
            ),
            FakeInteraction(id="int_2", output_text="No puedo abrir ese esquema de URL."),
        ],
    )

    reply = stack["agent"].send_message("Abre javascript:alert(1)")

    assert reply == "No puedo abrir ese esquema de URL."
    assert stack["opened_urls"] == []
    second_call = stack["client"].interactions.recorded_calls[1]
    result_text = second_call["input"][0]["result"][0]["text"]
    result_payload = json.loads(result_text)
    assert result_payload["status"] == "ERROR"
    assert result_payload["executed"] is False


def test_chat_cli_helpers_deep_prefix_and_raw_approval_banner() -> None:
    assert parse_cli_input("/deep diseña el esquema") == ("deep", "diseña el esquema")
    assert parse_cli_input("/DEEP   revisa seguridad  ") == ("deep", "revisa seguridad")
    assert parse_cli_input("/deep") == ("deep_empty", "")
    assert parse_cli_input("/reset") == ("reset", "")
    assert parse_cli_input("/exit") == ("exit", "")
    assert parse_cli_input("hola") == ("chat", "hola")

    full_command = (
        "python -c \"import sys; print('version exacta:', sys.version, 'sin abreviar')\""
    )
    now = datetime(2026, 12, 19, 19, 0, 0, tzinfo=timezone.utc)
    request = ApprovalRequest(
        id="req-raw-123",
        action_name="shell_exec",
        action_summary="Tool 'shell_exec' (args: command)",
        scope="openjarvis:shell_exec",
        created_at=now,
        expires_at=now + timedelta(seconds=180),
    )
    banner = format_approval_banner(
        ToolCall(name="shell_exec", args={"command": full_command}, is_high_impact=True),
        request,
    )

    assert "shell_exec" in banner
    assert full_command in banner
    assert "req-raw-123" in banner
