from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ApprovalStatus(str, Enum):
    """Lifecycle states of an approval request."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"


class ApprovalChannel(str, Enum):
    """Supported verification channels for human-in-the-loop approvals."""

    DTMF = "dtmf"
    VOICE = "voice"


class ApprovalRequest(BaseModel):
    """Represents a sensitive action waiting for human approval."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    action_name: str = Field(min_length=1)
    action_summary: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    created_at: datetime
    expires_at: datetime
    status: ApprovalStatus = ApprovalStatus.PENDING

    @field_validator("created_at", "expires_at")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timestamps must be timezone-aware UTC datetimes.")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _check_expiry_after_creation(self) -> ApprovalRequest:
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be greater than created_at.")
        return self


class Challenge(BaseModel):
    """One-time verification challenge storing only the SHA-256 digest."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    code_hash: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    attempts: int = Field(default=0, ge=0)
    used: bool = False


class Decision(BaseModel):
    """Outcome of a single verification attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool
    reason: str = Field(min_length=1)
    require_dtmf_fallback: bool = False
