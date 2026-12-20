from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.gate.models import ApprovalChannel

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_IDENTITY_PATH = DEFAULT_CONFIG_DIR / "identity.yaml"
DEFAULT_POLICIES_PATH = DEFAULT_CONFIG_DIR / "policies.yaml"


class IdentityConfig(BaseModel):
    """Assistant identity loaded exclusively from config/identity.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    aliases: list[str] = Field(min_length=1)
    locale: str = Field(min_length=2)

    @field_validator("name", "locale")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Value must not be empty or whitespace.")
        return cleaned

    @field_validator("aliases")
    @classmethod
    def _validate_aliases(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values]
        if any(not item for item in cleaned):
            raise ValueError("Aliases must not contain empty values.")
        return cleaned


class ApprovalPolicyConfig(BaseModel):
    """Security policy governing human-in-the-loop approval challenges."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ttl_seconds: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    channels_allowed: list[ApprovalChannel] = Field(min_length=1)
    require_dtmf_fallback_on_low_confidence: bool
    min_stt_confidence: float = Field(ge=0.0, le=1.0)


class PoliciesConfig(BaseModel):
    """Root policy configuration container."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approval: ApprovalPolicyConfig


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")

    return raw


def load_identity(config_path: Path | str | None = None) -> IdentityConfig:
    """Load and validate assistant identity configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_IDENTITY_PATH
    data = _load_yaml_mapping(path)
    return IdentityConfig.model_validate(data)


def load_policies(config_path: Path | str | None = None) -> PoliciesConfig:
    """Load and validate assistant security policy configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_POLICIES_PATH
    data = _load_yaml_mapping(path)
    return PoliciesConfig.model_validate(data)
