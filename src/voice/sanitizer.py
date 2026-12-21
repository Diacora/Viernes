from __future__ import annotations

import re

DEFAULT_MAX_SPEECH_CHARS = 450
TRUNCATION_SUFFIX = "El resto está en la tarjeta."

_SECRET_REPLACEMENT = "un dato sensible oculto"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Known provider API keys / tokens / JWTs
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bya29\.[0-9A-Za-z\-_]{15,}\b"),
    re.compile(r"\beyJ[0-9A-Za-z\-_]{10,}\.[0-9A-Za-z\-_]{10,}\.[0-9A-Za-z\-_]{10,}\b"),
    re.compile(r"\bBearer\s+[0-9A-Za-z\-_.~+/=]{12,}\b", re.IGNORECASE),
    # Explicit credential assignments (api_key=..., password: ..., token=...)
    re.compile(
        r"\b(?:api[_\-\s]?key|access[_\-\s]?token|refresh[_\-\s]?token|oauth[_\-\s]?token|"
        r"client[_\-\s]?secret|secret[_\-\s]?key|password|passwd|pwd|contrase[ñn]a|"
        r"clave\s+secreta|token)\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
    # OTP / verification codes near OTP context words
    re.compile(
        r"\b(?:c[óo]digo\s+(?:otp|temporal|de\s+verificaci[óo]n|de\s+aprobaci[óo]n)|"
        r"otp(?:\s+code)?|pin\s+de\s+seguridad|reto\s+otp)\s*(?:es\s+|[:=#\-]\s*|\s+)"
        r"[0-9A-Za-z\-]{4,12}\b",
        re.IGNORECASE,
    ),
)

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_BRACKET_ID_RE = re.compile(r"\[(?:[0-9a-fA-F]{6,}|(?:msg|id|req|ev|cal)[\-_][0-9A-Za-z\-_]{3,})\]")
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
_ISO_TIMESTAMP_RE = re.compile(
    r"\b(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})\b"
)
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+\.)\s+")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>\s*")
_HR_RE = re.compile(r"(?m)^\s*[-*_]{3,}\s*$")
_INLINE_MD_RE = re.compile(r"(\*\*|__|~~|`)")
_ITALIC_STAR_RE = re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n+")

_MONTH_NAMES_ES = (
    "",
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)


def _format_iso_for_speech(match: re.Match[str]) -> str:
    month_idx = int(match.group(2))
    day = int(match.group(3))
    hour = match.group(4)
    minute = match.group(5)
    month_word = _MONTH_NAMES_ES[month_idx] if 1 <= month_idx <= 12 else match.group(2)
    return f"{day} de {month_word} a las {hour}:{minute}"


def sanitize_for_speech(text: str, *, max_chars: int = DEFAULT_MAX_SPEECH_CHARS) -> str:
    """Clean assistant text for natural TTS playback while redacting secrets and OTPs."""
    if not text or not text.strip():
        return ""
    if max_chars < len(TRUNCATION_SUFFIX) + 20:
        max_chars = len(TRUNCATION_SUFFIX) + 20

    cleaned = text

    # 1. Redact secrets, API keys, tokens, passwords, and OTP codes FIRST
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(_SECRET_REPLACEMENT, cleaned)

    # 2. Replace fenced code blocks before stripping inline markdown
    cleaned = _FENCED_CODE_RE.sub(" un bloque de código en la tarjeta. ", cleaned)

    # 3. Preserve human label of Markdown links [label](url), replace bare URLs
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("un enlace", cleaned)

    # 4. Strip bracketed message/email IDs like [1a2963452ac48a4c]
    cleaned = _BRACKET_ID_RE.sub("", cleaned)

    # 5. Humanize raw ISO-8601 timestamps
    cleaned = _ISO_TIMESTAMP_RE.sub(_format_iso_for_speech, cleaned)

    # 6. Strip Markdown structural syntax (headings, bullets, blockquotes, bold, backticks)
    cleaned = _HR_RE.sub(" ", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_MD_RE.sub("", cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)

    # Collapse line breaks into clean spoken pauses
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    joined_parts: list[str] = []
    for line in lines:
        if line[-1] not in ".!?:;":
            joined_parts.append(f"{line}.")
        else:
            joined_parts.append(line)

    result = " ".join(joined_parts)
    result = _MULTI_NEWLINE_RE.sub(" ", result)
    result = _MULTI_SPACE_RE.sub(" ", result)
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    result = re.sub(r"\.{2,}", ".", result).strip()

    if len(result) <= max_chars:
        return result

    budget = max_chars - len(TRUNCATION_SUFFIX) - 1
    candidate = result[:budget].rstrip()

    # Prefer cutting at the last sentence boundary if it keeps at least half the budget
    sentence_cut = max(candidate.rfind(". "), candidate.rfind("? "), candidate.rfind("! "))
    if sentence_cut >= int(budget * 0.45):
        head = candidate[: sentence_cut + 1].strip()
    else:
        word_cut = candidate.rfind(" ")
        head = (candidate[:word_cut] if word_cut > 0 else candidate).rstrip(" ,;:-")
        if head and head[-1] not in ".!?":
            head = f"{head}."

    return f"{head} {TRUNCATION_SUFFIX}".strip()
