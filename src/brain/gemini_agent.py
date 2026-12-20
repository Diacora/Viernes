from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from src.adapters.openjarvis_runner import ToolCall, ViernesRunner
from src.config_loader import IdentityConfig
from src.gate.models import ApprovalChannel, ApprovalRequest, ApprovalStatus, Decision

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GEMINI_DEEP_MODEL = "gemini-4-neon"

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "browser_open_url",
        "description": (
            "Abre una URL HTTP o HTTPS válida en el navegador web predeterminado del usuario. "
            "Solo acepta esquemas http:// o https://."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "URL completa con esquema http:// o https:// (ej. https://www.youtube.com).",
                },
            },
            "required": ["url"],
        },
    },
    {
        "type": "function",
        "name": "screen_capture_local",
        "description": (
            "Toma una captura de pantalla local y la guarda en formato PNG únicamente dentro "
            "de .sandbox/screenshots/."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": (
                        "Nombre de archivo opcional terminado en .png sin rutas ni subdirectorios "
                        "(si se omite, se genera un nombre automático con marca de tiempo UTC)."
                    ),
                },
            },
        },
    },
    {
        "type": "function",
        "name": "shell_exec",
        "description": (
            "Ejecuta un comando de terminal en el equipo local. Es una acción de alto impacto "
            "protegida por aprobación humana fuera de banda; úsala solo cuando el usuario lo pida."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Comando exacto de terminal a ejecutar (ej. python --version).",
                },
            },
            "required": ["command"],
        },
    },
]

DECLARED_TOOL_NAMES = frozenset(tool["name"] for tool in TOOL_DECLARATIONS)

ApprovalPromptCallback = Callable[
    [ToolCall, ApprovalRequest, Decision | None],
    tuple[ApprovalChannel | str, str, float | None] | None,
]


def build_system_instruction(identity: IdentityConfig) -> str:
    """Build Gemini's system instruction exclusively from config/identity.yaml."""
    aliases = ", ".join(identity.aliases)
    return (
        f"Eres {identity.name} (alias: {aliases}), un asistente personal local-first "
        f"que responde de forma clara, concisa y útil en el idioma/región {identity.locale}. "
        "Puedes invocar las herramientas declaradas cuando el usuario pida acciones en su equipo. "
        "Las acciones de alto impacto (como shell_exec) requieren aprobación humana explícita "
        "verificada fuera de banda: nunca intentes adivinar códigos de aprobación ni reintentar "
        "autónomamente una acción que haya sido denegada, expirada o cancelada por el usuario."
    )


def _create_default_genai_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "tu_api_key_aqui":
        raise RuntimeError(
            "GEMINI_API_KEY no está configurada. Copia .env.example a .env y define tu clave real."
        )
    from google import genai

    return genai.Client(api_key=api_key)


class ViernesAgent:
    """Conversational Gemini agent routing every tool call through ViernesRunner."""

    def __init__(
        self,
        *,
        identity: IdentityConfig,
        runner: ViernesRunner,
        client: Any | None = None,
        model: str | None = None,
        deep_model: str | None = None,
        approval_callback: ApprovalPromptCallback | None = None,
        max_tool_rounds: int = 8,
    ) -> None:
        if max_tool_rounds <= 0:
            raise ValueError("max_tool_rounds must be positive.")

        self.identity = identity
        self.runner = runner
        self.client = client if client is not None else _create_default_genai_client()
        self.model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        self.deep_model = (
            deep_model or os.getenv("GEMINI_DEEP_MODEL") or DEFAULT_GEMINI_DEEP_MODEL
        ).strip()
        self.approval_callback = approval_callback
        self.max_tool_rounds = max_tool_rounds
        self.system_instruction = build_system_instruction(identity)
        self._previous_interaction_id: str | None = None

    def reset_conversation(self) -> None:
        """Clear server-side interaction chain for the standard conversation."""
        self._previous_interaction_id = None

    def _execute_tool_step(self, step_name: str, step_args: dict[str, Any]) -> dict[str, Any]:
        """Route a Gemini function_call strictly through ViernesRunner without leaking OTPs."""
        if step_name not in DECLARED_TOOL_NAMES:
            return {
                "status": "ERROR",
                "executed": False,
                "approved": False,
                "error": f"Tool '{step_name}' is not declared or allowed.",
            }

        tool_call = ToolCall(name=step_name, args=dict(step_args), is_high_impact=False)

        try:
            submit_result = self.runner.submit(tool_call)
        except ValueError as exc:
            return {
                "status": "ERROR",
                "executed": False,
                "approved": False,
                "error": str(exc),
            }

        if submit_result.executed:
            return {
                "status": submit_result.status,
                "executed": True,
                "approved": True,
                "output": submit_result.output,
            }

        if (
            submit_result.status == "PENDING_APPROVAL"
            and submit_result.request is not None
            and submit_result.request_id is not None
        ):
            if self.approval_callback is None:
                return {
                    "status": "DENIED",
                    "executed": False,
                    "approved": False,
                    "reason": "approval_callback_not_configured",
                }

            request = submit_result.request
            last_decision: Decision | None = None

            while request.status is ApprovalStatus.PENDING:
                prompt_answer = self.approval_callback(tool_call, request, last_decision)
                if prompt_answer is None:
                    return {
                        "status": "CANCELLED",
                        "executed": False,
                        "approved": False,
                        "reason": "user_cancelled",
                    }

                channel, entered_code, stt_confidence = prompt_answer
                try:
                    verify_result = self.runner.verify_attempt(
                        request_id=submit_result.request_id,
                        code=entered_code,
                        channel=channel,
                        stt_confidence=stt_confidence,
                    )
                except ValueError as exc:
                    return {
                        "status": "ERROR",
                        "executed": False,
                        "approved": False,
                        "error": str(exc),
                    }

                if verify_result.executed:
                    return {
                        "status": verify_result.status,
                        "executed": True,
                        "approved": True,
                        "output": verify_result.output,
                    }

                last_decision = verify_result.decision
                if request.status is not ApprovalStatus.PENDING:
                    reason = (
                        verify_result.decision.reason
                        if verify_result.decision is not None
                        else "denied"
                    )
                    return {
                        "status": verify_result.status,
                        "executed": False,
                        "approved": False,
                        "reason": reason,
                    }

            return {
                "status": request.status.value,
                "executed": False,
                "approved": False,
                "reason": last_decision.reason if last_decision is not None else "not_approved",
            }

        return {
            "status": submit_result.status,
            "executed": False,
            "approved": False,
            "reason": (
                submit_result.decision.reason
                if submit_result.decision is not None
                else "not_executed"
            ),
        }

    def send_message(self, user_text: str, *, use_deep: bool = False) -> str:
        """Send a user turn to Gemini and process any tool calls through ViernesRunner.

        Context routing policy (Level 1 manual routing):
        - Standard turns (`use_deep=False`) use `self.model` and chain server-side
          conversation context via `self._previous_interaction_id`.
        - Deep turns (`use_deep=True`) use `self.deep_model` in an isolated turn
          starting with `previous_interaction_id=None`, avoiding unnecessary history
          carry-over across model tiers while still chaining any tool rounds within
          that deep turn and preserving the standard conversation chain untouched.
        """
        cleaned = user_text.strip()
        if not cleaned:
            raise ValueError("Message must not be empty.")

        active_model = self.deep_model if use_deep else self.model
        turn_previous_id: str | None = None if use_deep else self._previous_interaction_id
        current_input: Any = cleaned

        for _ in range(self.max_tool_rounds):
            request_kwargs: dict[str, Any] = {
                "model": active_model,
                "input": current_input,
                "system_instruction": self.system_instruction,
                "tools": TOOL_DECLARATIONS,
            }
            if turn_previous_id is not None:
                request_kwargs["previous_interaction_id"] = turn_previous_id

            interaction = self.client.interactions.create(**request_kwargs)
            turn_previous_id = getattr(interaction, "id", None)

            steps = getattr(interaction, "steps", None) or []
            function_calls = [
                step for step in steps if getattr(step, "type", None) == "function_call"
            ]

            if not function_calls:
                if not use_deep:
                    self._previous_interaction_id = turn_previous_id
                return (getattr(interaction, "output_text", None) or "").strip()

            function_results: list[dict[str, Any]] = []
            for fc_step in function_calls:
                raw_args = getattr(fc_step, "arguments", None)
                args_dict = dict(raw_args) if isinstance(raw_args, dict) else {}
                tool_outcome = self._execute_tool_step(fc_step.name, args_dict)
                function_results.append(
                    {
                        "type": "function_result",
                        "name": fc_step.name,
                        "call_id": fc_step.id,
                        "result": [
                            {
                                "type": "text",
                                "text": json.dumps(tool_outcome, ensure_ascii=False),
                            }
                        ],
                    }
                )

            current_input = function_results

        if not use_deep:
            self._previous_interaction_id = turn_previous_id
        return "Se alcanzó el límite máximo de rondas de herramientas para este turno."
