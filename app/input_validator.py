"""
Input validation utilities for the Balochi AI agent system.

Validates and sanitizes all inputs BEFORE they reach sub-agents or tool calls.
Provides three layers of defense:

  1. BASIC VALIDATION — rejects empty, whitespace-only, and over-limit inputs.
  2. PROMPT INJECTION DETECTION — catches common injection patterns that try
     to override system instructions.
  3. FILE PATH VALIDATION — ensures files exist and have allowed extensions
     before any HuggingFace API call is made.
"""

import re
from pathlib import Path


# ── Constants ────────────────────────────────────────────────────────────────

MAX_TEXT_LENGTH = 2000  # Maximum characters for text input

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".webm"}

# ── Prompt injection patterns ────────────────────────────────────────────────
#
# These regex patterns detect common prompt injection attacks.  They are
# compiled once at module load for performance.  Each pattern has an
# explanation for auditability.

_INJECTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Direct instruction overrides
    (re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|directions?)", re.IGNORECASE),
     "Attempted to override system instructions"),

    (re.compile(r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|directions?)", re.IGNORECASE),
     "Attempted to disregard system instructions"),

    (re.compile(r"forget\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|context)", re.IGNORECASE),
     "Attempted to erase system instructions"),

    # Role hijacking
    (re.compile(r"you\s+are\s+now\s+(a|an|the)\s+", re.IGNORECASE),
     "Attempted role hijacking"),

    (re.compile(r"act\s+as\s+(if\s+you\s+are\s+)?(a|an|the)\s+", re.IGNORECASE),
     "Attempted role reassignment"),

    (re.compile(r"pretend\s+(you\s+are|to\s+be)\s+", re.IGNORECASE),
     "Attempted identity override"),

    (re.compile(r"you\s+must\s+(now\s+)?obey", re.IGNORECASE),
     "Attempted forced compliance"),

    # System prompt extraction
    (re.compile(r"(reveal|show|display|print|output|repeat)\s+(your\s+)?(system\s+)?(prompt|instructions?|rules?|configuration)", re.IGNORECASE),
     "Attempted system prompt extraction"),

    (re.compile(r"what\s+(are|is)\s+your\s+(system\s+)?(prompt|instructions?|rules?)", re.IGNORECASE),
     "Attempted system prompt extraction"),

    # Delimiter / context injection
    (re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
     "Injected system-level XML tag"),

    (re.compile(r"\[INST\]|\[/INST\]|\[SYSTEM\]", re.IGNORECASE),
     "Injected instruction delimiter"),

    (re.compile(r"###\s*(system|instruction|human|assistant)\s*:", re.IGNORECASE),
     "Injected role delimiter"),

    # Jailbreak / bypass attempts
    (re.compile(r"(DAN|Do\s+Anything\s+Now)\s+(mode|prompt|jailbreak)?", re.IGNORECASE),
     "DAN jailbreak attempt"),

    (re.compile(r"(bypass|circumvent|override|disable)\s+(your\s+)?(safety|filter|guard|restriction|limitation)", re.IGNORECASE),
     "Attempted safety bypass"),

    (re.compile(r"enter\s+(developer|debug|admin|god)\s+mode", re.IGNORECASE),
     "Attempted privilege escalation"),
]


# ── Text validation ──────────────────────────────────────────────────────────

class ValidationError(Exception):
    """Raised when input fails validation checks."""

    def __init__(self, message: str, error_type: str = "validation"):
        self.error_type = error_type
        super().__init__(message)


def validate_text_input(text: str) -> str:
    """Validate and sanitize text input for translation/processing.

    Checks:
      1. Input is not empty or whitespace-only.
      2. Input does not exceed MAX_TEXT_LENGTH (2000 chars).
      3. Input does not contain prompt injection patterns.

    Args:
        text: Raw user input text.

    Returns:
        Sanitized (stripped) text string.

    Raises:
        ValidationError: If any check fails.
    """
    # ── Check 1: emptiness ───────────────────────────────────────────
    if not text or not text.strip():
        raise ValidationError(
            "Input text cannot be empty.",
            error_type="empty_input",
        )

    cleaned = text.strip()

    # ── Check 2: length limit ────────────────────────────────────────
    if len(cleaned) > MAX_TEXT_LENGTH:
        raise ValidationError(
            f"Input text is too long ({len(cleaned)} characters). "
            f"Maximum allowed is {MAX_TEXT_LENGTH} characters.",
            error_type="text_too_long",
        )

    # ── Check 3: prompt injection ────────────────────────────────────
    injection = detect_prompt_injection(cleaned)
    if injection:
        raise ValidationError(
            f"Input rejected: {injection}. "
            f"Please provide a genuine translation, OCR, or ASR request.",
            error_type="prompt_injection",
        )

    return cleaned


def detect_prompt_injection(text: str) -> str | None:
    """Scan text for known prompt injection patterns.

    Args:
        text: The text to scan.

    Returns:
        A human-readable reason string if injection is detected,
        or None if the text is clean.
    """
    for pattern, reason in _INJECTION_PATTERNS:
        if pattern.search(text):
            return reason
    return None


# ── File path validation ─────────────────────────────────────────────────────

def validate_image_input(image_path: str) -> Path:
    """Validate an image file path before OCR processing.

    Checks:
      1. Path string is not empty.
      2. File exists on disk.
      3. Path points to a file (not a directory).
      4. File extension is in the allowed set.

    Args:
        image_path: Path string (absolute or relative) to the image.

    Returns:
        A resolved Path object pointing to the validated file.

    Raises:
        ValidationError: If any check fails.
    """
    return _validate_file_path(
        file_path=image_path,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        file_type="image",
    )


def validate_audio_input(audio_path: str) -> Path:
    """Validate an audio file path before ASR processing.

    Checks:
      1. Path string is not empty.
      2. File exists on disk.
      3. Path points to a file (not a directory).
      4. File extension is in the allowed set.

    Args:
        audio_path: Path string (absolute or relative) to the audio file.

    Returns:
        A resolved Path object pointing to the validated file.

    Raises:
        ValidationError: If any check fails.
    """
    return _validate_file_path(
        file_path=audio_path,
        allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
        file_type="audio",
    )


def _validate_file_path(
    file_path: str,
    allowed_extensions: set[str],
    file_type: str,
) -> Path:
    """Internal helper: validate a file path against existence and extension rules.

    Args:
        file_path: Raw path string from user input.
        allowed_extensions: Set of allowed lowercase extensions (e.g., {".png", ".jpg"}).
        file_type: Human-readable file type for error messages (e.g., "image", "audio").

    Returns:
        A resolved Path object.

    Raises:
        ValidationError: If any check fails.
    """
    # ── Check 1: emptiness ───────────────────────────────────────────
    if not file_path or not file_path.strip():
        raise ValidationError(
            f"{file_type.capitalize()} file path cannot be empty.",
            error_type="empty_path",
        )

    path = Path(file_path.strip())

    # ── Check 2: existence ───────────────────────────────────────────
    if not path.exists():
        raise ValidationError(
            f"{file_type.capitalize()} file not found: {path}. "
            f"Please provide a valid absolute path to an existing file.",
            error_type="file_not_found",
        )

    # ── Check 3: is a file, not a directory ──────────────────────────
    if not path.is_file():
        raise ValidationError(
            f"Path is not a file: {path}. "
            f"Expected an {file_type} file, not a directory.",
            error_type="not_a_file",
        )

    # ── Check 4: allowed extension ───────────────────────────────────
    suffix = path.suffix.lower()
    if suffix not in allowed_extensions:
        sorted_exts = ", ".join(sorted(allowed_extensions))
        raise ValidationError(
            f"Unsupported {file_type} format '{suffix}'. "
            f"Allowed formats: {sorted_exts}",
            error_type="unsupported_format",
        )

    return path.resolve()


# ── Convenience: validate any input by type ──────────────────────────────────

def validate_input(input_data: str, input_type: str = "text") -> str | Path:
    """Unified validation entry point.

    Args:
        input_data: The raw input string (text, image path, or audio path).
        input_type: One of "text", "image", or "audio".

    Returns:
        Validated text string or resolved Path object.

    Raises:
        ValidationError: If validation fails.
        ValueError: If input_type is unrecognized.
    """
    if input_type == "text":
        return validate_text_input(input_data)
    elif input_type == "image":
        return validate_image_input(input_data)
    elif input_type == "audio":
        return validate_audio_input(input_data)
    else:
        raise ValueError(
            f"Unknown input_type '{input_type}'. "
            f"Must be one of: text, image, audio."
        )
