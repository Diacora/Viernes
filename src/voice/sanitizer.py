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


_HOUR_WORDS_ES = (
    "doce",
    "una",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
)

_TIME_24H_RE = re.compile(
    r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?![\d:])(?:\s*(?:hrs?\.?|hs\.?|h\b\.?))?",
    re.IGNORECASE,
)
_NUM_UNIT_MIN_RE = re.compile(r"\b(\d+)\s*mins?\.?\b", re.IGNORECASE)
_NUM_UNIT_HR_RE = re.compile(r"\b(\d+)\s*(?:hrs?|hs)\.?\b", re.IGNORECASE)
_NUM_UNIT_SEG_RE = re.compile(r"\b(\d+)\s*segs?\.?\b", re.IGNORECASE)
_STANDALONE_ABBREV_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bp\.\s*ej\.", re.IGNORECASE), "por ejemplo"),
    (re.compile(r"\bej\.", re.IGNORECASE), "ejemplo"),
    (re.compile(r"\betc\.", re.IGNORECASE), "etcétera"),
    (re.compile(r"\baprox\.", re.IGNORECASE), "aproximadamente"),
    (re.compile(r"\bmins\.?\b", re.IGNORECASE), "minutos"),
    (re.compile(r"\bmin\.?\b", re.IGNORECASE), "minutos"),
    (re.compile(r"\bhrs\.?\b", re.IGNORECASE), "horas"),
    (re.compile(r"\bsegs\.?\b", re.IGNORECASE), "segundos"),
)


def _format_spanish_time_24h(hour: int, minute: int) -> str:
    """Convert 24-hour clock time (HH:MM) into natural Spanish spoken form."""
    if hour == 0:
        period = "de la noche" if minute == 0 else "de la madrugada"
    elif 1 <= hour <= 4:
        period = "de la madrugada"
    elif 5 <= hour <= 11:
        period = "de la mañana"
    elif hour == 12:
        period = "del día"
    elif 13 <= hour <= 18:
        period = "de la tarde"
    else:
        period = "de la noche"

    hour_12 = hour % 12
    hour_word = _HOUR_WORDS_ES[12 if hour_12 == 0 else hour_12]

    if minute == 0:
        return f"{hour_word} {period}"
    if minute == 15:
        return f"{hour_word} y cuarto {period}"
    if minute == 30:
        return f"{hour_word} y media {period}"
    return f"{hour_word} con {minute} {period}"


def _replace_time_24h(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    return _format_spanish_time_24h(hour, minute)


def _expand_prosody_abbreviations(text: str) -> str:
    out = _NUM_UNIT_MIN_RE.sub(
        lambda m: f"{m.group(1)} {'minuto' if m.group(1) == '1' else 'minutos'}",
        text,
    )
    out = _NUM_UNIT_HR_RE.sub(
        lambda m: f"{m.group(1)} {'hora' if m.group(1) == '1' else 'horas'}",
        out,
    )
    out = _NUM_UNIT_SEG_RE.sub(
        lambda m: f"{m.group(1)} {'segundo' if m.group(1) == '1' else 'segundos'}",
        out,
    )
    for pattern, replacement in _STANDALONE_ABBREV_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def _format_iso_for_speech(match: re.Match[str]) -> str:
    month_idx = int(match.group(2))
    day = int(match.group(3))
    hour = int(match.group(4))
    minute = int(match.group(5))
    month_word = _MONTH_NAMES_ES[month_idx] if 1 <= month_idx <= 12 else match.group(2)
    return f"{day} de {month_word} a las {_format_spanish_time_24h(hour, minute)}"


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

    # 5. Humanize raw ISO-8601 timestamps and 24h HH:MM times for natural Spanish TTS
    cleaned = _ISO_TIMESTAMP_RE.sub(_format_iso_for_speech, cleaned)
    cleaned = _TIME_24H_RE.sub(_replace_time_24h, cleaned)

    # 6. Strip Markdown structural syntax (headings, bullets, blockquotes, bold, backticks)
    cleaned = _HR_RE.sub(" ", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_MD_RE.sub("", cleaned)
    cleaned = _ITALIC_STAR_RE.sub(r"\1", cleaned)

    # 7. Expand common abbreviations and smooth choppy separators for spoken prosody
    cleaned = _expand_prosody_abbreviations(cleaned)
    cleaned = re.sub(r"\s*\|\s*", ", ", cleaned)
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)

    # Collapse line breaks into clean spoken pauses without jarring punctuation clusters
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    joined_parts: list[str] = []
    for idx, line in enumerate(lines):
        if line.endswith(":") and idx < len(lines) - 1:
            joined_parts.append(f"{line[:-1].rstrip()},")
        elif line[-1] not in ".!?:;,":
            joined_parts.append(f"{line}.")
        else:
            joined_parts.append(line)

    result = " ".join(joined_parts)
    result = _MULTI_NEWLINE_RE.sub(" ", result)
    result = _MULTI_SPACE_RE.sub(" ", result)
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    result = re.sub(r"([,!?:;])\.", r"\1", result)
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


_ABBREV_ENDINGS = (
    "p. ej.",
    "ej.",
    "sr.",
    "sra.",
    "srta.",
    "dr.",
    "dra.",
    "ing.",
    "lic.",
    "prof.",
    "etc.",
    "vs.",
    "no.",
    "núm.",
    "tel.",
)
_SINGLE_LETTER_ABBREV_RE = re.compile(r"(?:^|\s)[a-z]\.$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


def _ends_with_abbreviation(text: str) -> bool:
    lowered = text.lower()
    if any(lowered.endswith(abbr) for abbr in _ABBREV_ENDINGS):
        return True
    return bool(_SINGLE_LETTER_ABBREV_RE.search(lowered))


def _split_long_clause(sentence: str, max_chars: int) -> list[str]:
    text = sentence.strip()
    if len(text) <= max_chars:
        return [text] if text else []

    pieces: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        cut = max(window.rfind("; "), window.rfind(": "), window.rfind(", "))
        if cut >= int(max_chars * 0.4):
            head = remaining[: cut + 1].strip()
            remaining = remaining[cut + 1 :].strip()
        else:
            word_cut = window.rfind(" ")
            if word_cut > 0:
                head = remaining[:word_cut].strip()
                remaining = remaining[word_cut + 1 :].strip()
            else:
                head = window.strip()
                remaining = remaining[max_chars:].strip()
        if head:
            pieces.append(head)
    if remaining:
        pieces.append(remaining)
    return pieces


def chunk_sentences(text: str, *, max_chunk_chars: int = 180) -> list[str]:
    """Split sanitized text into natural spoken sentence chunks for low-latency streaming TTS.

    Preserves decimals and common Spanish abbreviations while keeping the first chunk
    short enough to begin speaking immediately as subsequent chunks synthesize.
    """
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    limit = max(40, int(max_chunk_chars))

    raw_parts = _SENTENCE_SPLIT_RE.split(cleaned)
    merged_sentences: list[str] = []
    for part in raw_parts:
        token = part.strip()
        if not token:
            continue
        if merged_sentences:
            is_abbrev = _ends_with_abbreviation(merged_sentences[-1])
            is_tiny = len(merged_sentences[-1]) < 14
            if is_abbrev or is_tiny:
                merged_sentences[-1] = f"{merged_sentences[-1]} {token}"
                continue
        merged_sentences.append(token)

    chunks: list[str] = []
    for sentence in merged_sentences:
        chunks.extend(_split_long_clause(sentence, limit))

    # Avoid tiny orphaned last fragments when safe to attach to previous chunk
    if len(chunks) >= 2 and len(chunks[-1]) < 12 and (len(chunks[-2]) + 1 + len(chunks[-1])) <= limit:
        chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
        chunks.pop()

    return chunks

