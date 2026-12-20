from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.gate.models import ApprovalChannel, ApprovalRequest, ApprovalStatus, Challenge, Decision
from src.gate.verifier import ApprovalVerifier
from src.telemetry.audit_log import AuditLogger

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OPENJARVIS_CONFIG_PATH = PROJECT_ROOT / "config" / "openjarvis.yaml"

PLACEHOLDER_PREFIX = "PLACEHOLDER_"
FORBIDDEN_FLOATING_REFS = frozenset({"main", "master", "head", "latest", "develop", "dev"})

ChallengeNotifier = Callable[[ApprovalRequest, str], None]


class OpenJarvisConfig(BaseModel):
    """Isolated configuration for pinning and sandboxing the OpenJarvis adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repository: str = Field(min_length=1)
    pinned_ref: str = Field(min_length=1)
    high_impact_tools: list[str] = Field(min_length=1)
    sandbox_dir: str = Field(min_length=1)

    @field_validator("repository", "sandbox_dir")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Value must not be empty or whitespace.")
        return cleaned

    @field_validator("pinned_ref")
    @classmethod
    def _reject_floating_refs(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("pinned_ref must not be empty.")
        lowered = cleaned.lower()
        if lowered in FORBIDDEN_FLOATING_REFS or lowered.startswith("refs/heads/"):
            raise ValueError(
                f"Floating branch reference '{cleaned}' is forbidden; "
                "pin an explicit release tag or commit SHA."
            )
        return cleaned

    @field_validator("high_impact_tools")
    @classmethod
    def _validate_high_impact_tools(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values]
        if any(not item for item in cleaned):
            raise ValueError("high_impact_tools must not contain empty tool names.")
        return cleaned

    def is_pinned_to_concrete_ref(self) -> bool:
        """Return True only once pinned_ref replaces the explicit placeholder."""
        return not self.pinned_ref.upper().startswith(PLACEHOLDER_PREFIX)

    def resolve_sandbox_dir(self, base_dir: Path | None = None) -> Path:
        root = base_dir if base_dir is not None else PROJECT_ROOT
        candidate = Path(self.sandbox_dir)
        return candidate if candidate.is_absolute() else (root / candidate).resolve()


def load_openjarvis_config(config_path: Path | str | None = None) -> OpenJarvisConfig:
    """Load and validate config/openjarvis.yaml."""
    path = Path(config_path) if config_path is not None else DEFAULT_OPENJARVIS_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"OpenJarvis configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"OpenJarvis configuration must contain a YAML mapping: {path}")

    return OpenJarvisConfig.model_validate(raw)


class ToolCall(BaseModel):
    """Tool invocation request routed through the human-in-the-loop gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    is_high_impact: bool = False

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Tool name must not be empty.")
        return cleaned


class ExecutionResult(BaseModel):
    """Agent-facing result of submitting or verifying a ToolCall.

    Security invariant: never includes plaintext approval codes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = Field(min_length=1)
    executed: bool
    action_name: str = Field(min_length=1)
    request_id: str | None = None
    output: dict[str, Any] | None = None
    decision: Decision | None = None
    request: ApprovalRequest | None = None
    challenge: Challenge | None = None


class OpenJarvisEngine(Protocol):
    """Isolated adapter boundary between ViernesRunner and an execution engine."""

    engine_name: str

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        """Execute a single tool call within the isolated adapter."""
        ...


class SimulatedSandboxEngine:
    """Non-destructive local adapter used until a pinned OpenJarvis runtime is attached."""

    engine_name = "simulated-sandbox"

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        resolved_sandbox = sandbox_dir.resolve()
        resolved_sandbox.mkdir(parents=True, exist_ok=True)

        for path_key in ("path", "file_path", "target_path"):
            raw_target = tool_call.args.get(path_key)
            if isinstance(raw_target, str) and not tool_call.is_high_impact:
                candidate = (resolved_sandbox / raw_target).resolve()
                if not candidate.is_relative_to(resolved_sandbox):
                    raise ValueError(
                        f"Sandbox path traversal rejected for '{tool_call.name}': {raw_target}"
                    )

        return {
            "engine": self.engine_name,
            "tool": tool_call.name,
            "args": dict(tool_call.args),
            "sandbox_dir": str(resolved_sandbox),
            "simulated": True,
            "summary": f"Simulated execution of '{tool_call.name}' completed safely.",
        }


class OpenJarvisAdapterHook:
    """Clean hook for connecting a pinned OpenJarvis runtime without modifying its internals."""

    engine_name = "openjarvis-pinned"

    def __init__(
        self,
        config: OpenJarvisConfig,
        executor: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self._executor = executor

    def execute(self, tool_call: ToolCall, sandbox_dir: Path) -> dict[str, Any]:
        if not self.config.is_pinned_to_concrete_ref():
            raise RuntimeError(
                "OpenJarvis runtime cannot run with a placeholder ref "
                f"('{self.config.pinned_ref}'). Pin an exact tag or commit SHA "
                "in config/openjarvis.yaml first."
            )

        resolved_sandbox = sandbox_dir.resolve()
        resolved_sandbox.mkdir(parents=True, exist_ok=True)

        if self._executor is not None:
            return self._executor(tool_call.name, dict(tool_call.args), resolved_sandbox)

        try:
            module = importlib.import_module("openjarvis")
        except ImportError as exc:
            raise RuntimeError(
                f"Pinned OpenJarvis ref '{self.config.pinned_ref}' is not installed in this "
                "environment. Install the pinned ref or pass an explicit executor hook."
            ) from exc

        dispatch = getattr(module, "execute_tool", None)
        if not callable(dispatch):
            raise RuntimeError(
                "Installed 'openjarvis' package does not expose 'execute_tool'; "
                "provide a custom adapter callable via OpenJarvisAdapterHook(config, executor=...)."
            )

        return dispatch(tool_call.name, dict(tool_call.args), resolved_sandbox)


class ViernesRunner:
    """Wraps tool execution behind ApprovalVerifier and AuditLogger."""

    def __init__(
        self,
        *,
        verifier: ApprovalVerifier,
        audit_logger: AuditLogger,
        config: OpenJarvisConfig,
        engine: OpenJarvisEngine | None = None,
        challenge_notifier: ChallengeNotifier | None = None,
        sandbox_dir: Path | None = None,
    ) -> None:
        self.verifier = verifier
        self.audit_logger = audit_logger
        self.config = config
        self.engine: OpenJarvisEngine = engine if engine is not None else SimulatedSandboxEngine()
        self.challenge_notifier = challenge_notifier
        self.sandbox_dir = (
            Path(sandbox_dir).resolve()
            if sandbox_dir is not None
            else config.resolve_sandbox_dir()
        )
        self._high_impact_set = frozenset(config.high_impact_tools)
        self._pending_calls: dict[str, ToolCall] = {}

    def is_high_impact(self, tool_call: ToolCall) -> bool:
        """Return True if the call is flagged high-impact or listed in policy."""
        return tool_call.is_high_impact or (tool_call.name in self._high_impact_set)

    def submit(self, tool_call: ToolCall) -> ExecutionResult:
        """Execute low-impact actions immediately; gate high-impact actions behind approval."""
        if not self.is_high_impact(tool_call):
            execution_id = f"low-{uuid4()}"
            output = self.engine.execute(tool_call, self.sandbox_dir)
            self.audit_logger.log_decision(
                request_id=execution_id,
                action_name=tool_call.name,
                channel="sandbox",
                approved=True,
                reason="low_impact_auto_allowed",
            )
            return ExecutionResult(
                status="EXECUTED",
                executed=True,
                action_name=tool_call.name,
                request_id=execution_id,
                output=output,
            )

        if self.challenge_notifier is None:
            raise RuntimeError(
                "High-impact tool execution blocked: a challenge_notifier callback is required "
                "to deliver the one-time approval code out-of-band."
            )

        arg_keys = ", ".join(sorted(tool_call.args.keys())) if tool_call.args else "none"
        request, challenge, plain_code = self.verifier.create_challenge(
            action_name=tool_call.name,
            action_summary=f"Tool '{tool_call.name}' (args: {arg_keys})",
            scope=f"openjarvis:{tool_call.name}",
        )
        self._pending_calls[request.id] = tool_call

        try:
            self.challenge_notifier(request, plain_code)
        except Exception:
            self._pending_calls.pop(request.id, None)
            raise

        return ExecutionResult(
            status="PENDING_APPROVAL",
            executed=False,
            action_name=tool_call.name,
            request_id=request.id,
            request=request,
            challenge=challenge,
        )

    def verify_attempt(
        self,
        request_id: str,
        code: str,
        channel: ApprovalChannel | str,
        stt_confidence: float | None = None,
    ) -> ExecutionResult:
        """Verify an approval attempt and execute the queued tool only when approved."""
        pending_call = self._pending_calls.get(request_id)
        decision = self.verifier.verify(
            request_id=request_id,
            code=code,
            channel=channel,
            stt_confidence=stt_confidence,
        )
        request = self.verifier.get_request(request_id)
        challenge = self.verifier.get_challenge(request_id)

        action_name = (
            pending_call.name
            if pending_call is not None
            else (request.action_name if request is not None else "unknown")
        )

        if self.verifier.audit_logger is None:
            self.audit_logger.log_decision(
                request_id=request_id,
                action_name=action_name,
                channel=channel,
                approved=decision.approved,
                reason=decision.reason,
            )

        if decision.approved:
            approved_call = self._pending_calls.pop(request_id, None)
            if approved_call is None:
                return ExecutionResult(
                    status="NOT_FOUND",
                    executed=False,
                    action_name=action_name,
                    request_id=request_id,
                    decision=decision,
                    request=request,
                    challenge=challenge,
                )

            output = self.engine.execute(approved_call, self.sandbox_dir)
            return ExecutionResult(
                status="EXECUTED",
                executed=True,
                action_name=approved_call.name,
                request_id=request_id,
                output=output,
                decision=decision,
                request=request,
                challenge=challenge,
            )

        if request is not None and request.status in {
            ApprovalStatus.EXPIRED,
            ApprovalStatus.DENIED,
        }:
            self._pending_calls.pop(request_id, None)

        status = request.status.value if request is not None else "NOT_FOUND"
        return ExecutionResult(
            status=status,
            executed=False,
            action_name=action_name,
            request_id=request_id,
            decision=decision,
            request=request,
            challenge=challenge,
        )
