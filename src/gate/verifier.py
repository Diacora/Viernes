from __future__ import annotations

import hashlib
import hmac
import math
import secrets
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from src.config_loader import ApprovalPolicyConfig
from src.gate.models import ApprovalChannel, ApprovalRequest, ApprovalStatus, Challenge, Decision
from src.telemetry.audit_log import AuditLogger


def hash_code(request_id: str, code: str) -> str:
    """Return the domain-separated SHA-256 hex digest for a challenge code."""
    normalized = code.strip()
    payload = f"{request_id}:{normalized}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_numeric_code(length: int = 6) -> str:
    """Generate a cryptographically secure numeric one-time code."""
    if length < 4:
        raise ValueError("Challenge code length must be at least 4 digits.")
    return f"{secrets.randbelow(10 ** length):0{length}d}"


class ApprovalVerifier:
    """Issues and verifies one-time human-in-the-loop approval challenges."""

    def __init__(
        self,
        policy: ApprovalPolicyConfig,
        audit_logger: AuditLogger | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.policy = policy
        self.audit_logger = audit_logger
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))
        self._requests: dict[str, ApprovalRequest] = {}
        self._challenges: dict[str, Challenge] = {}

    def _now_utc(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Verifier clock must return a timezone-aware datetime.")
        return now.astimezone(timezone.utc)

    def _record_decision(
        self,
        *,
        request_id: str,
        action_name: str,
        channel: ApprovalChannel | str,
        decision: Decision,
        timestamp: datetime,
    ) -> Decision:
        if self.audit_logger is not None:
            self.audit_logger.log_decision(
                request_id=request_id,
                action_name=action_name,
                channel=channel,
                approved=decision.approved,
                reason=decision.reason,
                timestamp=timestamp,
            )
        return decision

    def create_challenge(
        self,
        action_name: str,
        action_summary: str,
        scope: str,
        code_length: int = 6,
    ) -> tuple[ApprovalRequest, Challenge, str]:
        """Create a pending request and a one-time challenge.

        Returns (request, challenge, plaintext_code). The plaintext code is only
        returned once for out-of-band delivery and is never stored by the verifier.
        """
        now = self._now_utc()
        request_id = str(uuid4())
        expires_at = now + timedelta(seconds=self.policy.ttl_seconds)

        request = ApprovalRequest(
            id=request_id,
            action_name=action_name,
            action_summary=action_summary,
            scope=scope,
            created_at=now,
            expires_at=expires_at,
            status=ApprovalStatus.PENDING,
        )
        code = generate_numeric_code(length=code_length)
        challenge = Challenge(
            request_id=request_id,
            code_hash=hash_code(request_id, code),
        )

        self._requests[request_id] = request
        self._challenges[request_id] = challenge
        return request, challenge, code

    def get_request(self, request_id: str) -> ApprovalRequest | None:
        return self._requests.get(request_id)

    def get_challenge(self, request_id: str) -> Challenge | None:
        return self._challenges.get(request_id)

    def verify(
        self,
        request_id: str,
        code: str,
        channel: ApprovalChannel | str,
        stt_confidence: float | None = None,
    ) -> Decision:
        """Verify an approval attempt according to active policy rules."""
        now = self._now_utc()
        request = self._requests.get(request_id)
        challenge = self._challenges.get(request_id)
        action_name = request.action_name if request is not None else "unknown"

        try:
            parsed_channel = (
                channel if isinstance(channel, ApprovalChannel) else ApprovalChannel(channel)
            )
        except ValueError:
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=str(channel),
                decision=Decision(approved=False, reason="channel_not_allowed"),
                timestamp=now,
            )

        if parsed_channel not in self.policy.channels_allowed:
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=False, reason="channel_not_allowed"),
                timestamp=now,
            )

        if request is None or challenge is None:
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=False, reason="challenge_not_found"),
                timestamp=now,
            )

        if challenge.used:
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=False, reason="challenge_already_used"),
                timestamp=now,
            )

        if now >= request.expires_at:
            request.status = ApprovalStatus.EXPIRED
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=False, reason="challenge_expired"),
                timestamp=now,
            )

        if challenge.attempts >= self.policy.max_attempts:
            request.status = ApprovalStatus.DENIED
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=False, reason="max_attempts_exceeded"),
                timestamp=now,
            )

        if parsed_channel is ApprovalChannel.VOICE:
            if stt_confidence is not None and (
                not math.isfinite(stt_confidence) or not 0.0 <= stt_confidence <= 1.0
            ):
                raise ValueError("stt_confidence must be a finite float between 0.0 and 1.0.")

            if stt_confidence is None or stt_confidence < self.policy.min_stt_confidence:
                reason = (
                    "missing_stt_confidence"
                    if stt_confidence is None
                    else "low_stt_confidence"
                )
                return self._record_decision(
                    request_id=request_id,
                    action_name=action_name,
                    channel=parsed_channel,
                    decision=Decision(
                        approved=False,
                        reason=reason,
                        require_dtmf_fallback=self.policy.require_dtmf_fallback_on_low_confidence,
                    ),
                    timestamp=now,
                )

        challenge.attempts += 1
        candidate_hash = hash_code(request_id, code)

        if hmac.compare_digest(challenge.code_hash, candidate_hash):
            challenge.used = True
            request.status = ApprovalStatus.APPROVED
            return self._record_decision(
                request_id=request_id,
                action_name=action_name,
                channel=parsed_channel,
                decision=Decision(approved=True, reason="approved"),
                timestamp=now,
            )

        if challenge.attempts >= self.policy.max_attempts:
            request.status = ApprovalStatus.DENIED
            reason = "invalid_code_max_attempts_reached"
        else:
            reason = "invalid_code"

        return self._record_decision(
            request_id=request_id,
            action_name=action_name,
            channel=parsed_channel,
            decision=Decision(approved=False, reason=reason),
            timestamp=now,
        )
