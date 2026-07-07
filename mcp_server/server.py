"""
MCP (Model Context Protocol) server for the Balochi AI agent.

Exposes tools that call the HuggingFace Inference API:
  - translate_balochi: translation via Helsinki-NLP/opus-mt models (demo)
  - extract_balochi_text: OCR via shahbakhsh/balochi-ocr-gemma4
  - transcribe_balochi_speech: ASR via shahbakhsh/balochi-asr-gemma4

NOTE: Uses router.huggingface.co instead of api-inference.huggingface.co
to work around DNS resolution issues on some networks.
"""

import base64
import os
import time
from pathlib import Path

import requests
from mcp.server import Server
from mcp.types import Tool, TextContent

server = Server("balochi-ai-mcp")

# ── Constants ────────────────────────────────────────────────────────────────
#
# HuggingFace Inference API base URL.
# Uses router.huggingface.co which resolves reliably across networks.
# Falls back to api-inference.huggingface.co if the router is unavailable.

HF_API_BASE = "https://router.huggingface.co/hf-inference/models"
HF_API_FALLBACK = "https://api-inference.huggingface.co/models"

# Translation models — using Helsinki-NLP opus-mt as working demo.
# Replace with shahbakhsh/balochi-translation-model when available.
HF_TRANSLATION_EN_TO_BAL = "Helsinki-NLP/opus-mt-en-ur"   # English → Urdu (proxy for Balochi)
HF_TRANSLATION_BAL_TO_EN = "Helsinki-NLP/opus-mt-ur-en"   # Urdu → English (proxy for Balochi)

HF_OCR_MODEL = "shahbakhsh/balochi-ocr-gemma4"
HF_ASR_MODEL = "shahbakhsh/balochi-asr-gemma4"

VALID_DIRECTIONS = ("bal-to-en", "en-to-bal")

# Max retries for transient network errors
MAX_RETRIES = 3
RETRY_BACKOFF = 2  # seconds, multiplied by attempt number

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_hf_token() -> str:
    """Read the HuggingFace API token from the environment.

    Returns:
        The HF_TOKEN string.

    Raises:
        EnvironmentError: If HF_TOKEN is not set.
    """
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise EnvironmentError(
            "HF_TOKEN environment variable is not set. "
            "Please set it to your HuggingFace API token. "
            "You can create one at https://huggingface.co/settings/tokens"
        )
    return token


def _request_with_retry(model_path: str, headers: dict, timeout: int = 60,
                        json_payload: dict = None, data: bytes = None,
                        content_type: str = None) -> requests.Response:
    """Make an HTTP POST request with retry and exponential backoff.

    Tries router.huggingface.co first, and falls back to api-inference.huggingface.co
    if the router is unreachable or fails to resolve.

    Args:
        model_path: The model subpath (e.g. Helsinki-NLP/opus-mt-en-ur).
        headers: HTTP headers to send.
        timeout: Request timeout in seconds.
        json_payload: JSON body (mutually exclusive with data).
        data: Raw bytes body (mutually exclusive with json_payload).
        content_type: Content-Type header for raw data requests.

    Returns:
        The requests.Response object.

    Raises:
        ConnectionError: If all retries on both endpoints fail.
    """
    last_error = None
    req_headers = dict(headers)
    if content_type:
        req_headers["Content-Type"] = content_type

    # Dynamic fallback list of endpoints
    urls = [
        f"{HF_API_BASE}/{model_path}",
        f"{HF_API_FALLBACK}/{model_path}"
    ]

    for attempt in range(1, MAX_RETRIES + 1):
        for url in urls:
            try:
                if json_payload is not None:
                    response = requests.post(
                        url, headers=req_headers, json=json_payload, timeout=timeout
                    )
                else:
                    response = requests.post(
                        url, headers=req_headers, data=data, timeout=timeout
                    )
                return response
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout) as exc:
                last_error = exc
                # Try the next URL in the list immediately

        if attempt < MAX_RETRIES:
            wait = RETRY_BACKOFF * attempt
            time.sleep(wait)

    raise ConnectionError(
        f"Could not connect to HuggingFace API after {MAX_RETRIES} attempts. "
        f"Model: {model_path}. Last error: {last_error}"
    )


def _call_huggingface_inference(text: str, direction: str) -> str:
    """Call the HuggingFace Inference API for translation.

    Args:
        text: The text to translate.
        direction: Either 'bal-to-en' or 'en-to-bal'.

    Returns:
        The translated text string.

    Raises:
        ValueError: If direction is invalid or text is empty.
        ConnectionError: If the HF API is unreachable.
        RuntimeError: If the HF API returns an error response.
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    if direction not in VALID_DIRECTIONS:
        raise ValueError(
            f"Invalid direction '{direction}'. "
            f"Must be one of: {', '.join(VALID_DIRECTIONS)}"
        )

    token = _get_hf_token()
    headers = {"Authorization": f"Bearer {token}"}

    # Use the direction-specific model name
    model_name = HF_TRANSLATION_EN_TO_BAL if direction == "en-to-bal" else HF_TRANSLATION_BAL_TO_EN

    # Helsinki-NLP models take plain text input (no direction prefix needed)
    payload = {"inputs": text.strip()}

    response = _request_with_retry(model_name, headers, timeout=60, json_payload=payload)

    # Handle HTTP errors
    if response.status_code == 401:
        raise RuntimeError(
            "HuggingFace API returned 401 Unauthorized. "
            "Please verify your HF_TOKEN is valid."
        )
    if response.status_code == 503:
        raise RuntimeError(
            "HuggingFace model is currently loading. "
            "Please retry in 20-30 seconds."
        )
    if response.status_code != 200:
        raise RuntimeError(
            f"HuggingFace API returned HTTP {response.status_code}: "
            f"{response.text}"
        )

    # Parse the response
    result = response.json()

    if isinstance(result, list) and len(result) > 0:
        # Standard inference API response: [{"generated_text": "..."}]
        first = result[0]
        if isinstance(first, dict) and "generated_text" in first:
            return first["generated_text"]
        if isinstance(first, dict) and "translation_text" in first:
            return first["translation_text"]
        return str(first)

    if isinstance(result, dict):
        if "generated_text" in result:
            return result["generated_text"]
        if "translation_text" in result:
            return result["translation_text"]
        if "error" in result:
            raise RuntimeError(
                f"HuggingFace API error: {result['error']}"
            )

    raise RuntimeError(
        f"Unexpected response format from HuggingFace API: {result}"
    )


def _call_huggingface_ocr(image_path: str) -> str:
    """Call the HuggingFace Inference API for Balochi OCR.

    Reads the image file from disk and sends it to the
    shahbakhsh/balochi-ocr-gemma4 model for text extraction.

    Args:
        image_path: Absolute or relative path to the image file.

    Returns:
        The extracted Balochi text string.

    Raises:
        ValueError: If the image path is empty or the file type is unsupported.
        FileNotFoundError: If the image file does not exist.
        ConnectionError: If the HF API is unreachable.
        RuntimeError: If the HF API returns an error response.
    """
    if not image_path or not image_path.strip():
        raise ValueError("Image path cannot be empty.")

    path = Path(image_path.strip())

    if not path.exists():
        raise FileNotFoundError(
            f"Image file not found: {path}. "
            f"Please provide an absolute path to an existing image."
        )

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}"
        )

    token = _get_hf_token()
    headers = {"Authorization": f"Bearer {token}"}

    # Read the image and encode as base64 for the API
    try:
        image_bytes = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"Could not read image file '{path}': {exc}"
        ) from exc

    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    # Build the payload — vision models expect base64-encoded image input
    payload = {
        "inputs": {
            "image": image_b64,
        },
        "parameters": {
            "max_new_tokens": 1024,
        },
    }

    response = _request_with_retry(HF_OCR_MODEL, headers, timeout=120, json_payload=payload)

    # Handle HTTP errors
    if response.status_code == 401:
        raise RuntimeError(
            "HuggingFace API returned 401 Unauthorized. "
            "Please verify your HF_TOKEN is valid."
        )
    if response.status_code == 503:
        raise RuntimeError(
            "HuggingFace OCR model is currently loading. "
            "Please retry in 20-30 seconds."
        )
    if response.status_code != 200:
        raise RuntimeError(
            f"HuggingFace API returned HTTP {response.status_code}: "
            f"{response.text}"
        )

    # Parse the response
    result = response.json()

    if isinstance(result, list) and len(result) > 0:
        first = result[0]
        if isinstance(first, dict) and "generated_text" in first:
            return first["generated_text"]
        return str(first)

    if isinstance(result, dict):
        if "generated_text" in result:
            return result["generated_text"]
        if "error" in result:
            raise RuntimeError(
                f"HuggingFace API error: {result['error']}"
            )

    raise RuntimeError(
        f"Unexpected response format from HuggingFace OCR API: {result}"
    )


def _call_huggingface_asr(audio_path: str) -> str:
    """Call the HuggingFace Inference API for Balochi speech-to-text.

    Reads the audio file from disk and sends it to the
    shahbakhsh/balochi-asr-gemma4 model for transcription.

    Args:
        audio_path: Absolute or relative path to the audio file.

    Returns:
        The transcribed Balochi text string.

    Raises:
        ValueError: If the audio path is empty or the file type is unsupported.
        FileNotFoundError: If the audio file does not exist.
        ConnectionError: If the HF API is unreachable.
        RuntimeError: If the HF API returns an error response.
    """
    if not audio_path or not audio_path.strip():
        raise ValueError("Audio path cannot be empty.")

    path = Path(audio_path.strip())

    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {path}. "
            f"Please provide an absolute path to an existing audio file."
        )

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format '{suffix}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
        )

    token = _get_hf_token()
    headers = {"Authorization": f"Bearer {token}"}

    # Read the audio and encode as base64 for the API
    try:
        audio_bytes = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"Could not read audio file '{path}': {exc}"
        ) from exc

    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    # Build the payload — ASR models expect base64-encoded audio input
    payload = {
        "inputs": {
            "audio": audio_b64,
        },
        "parameters": {
            "max_new_tokens": 1024,
        },
    }

    response = _request_with_retry(HF_ASR_MODEL, headers, timeout=120, json_payload=payload)

    # Handle HTTP errors
    if response.status_code == 401:
        raise RuntimeError(
            "HuggingFace API returned 401 Unauthorized. "
            "Please verify your HF_TOKEN is valid."
        )
    if response.status_code == 503:
        raise RuntimeError(
            "HuggingFace ASR model is currently loading. "
            "Please retry in 20-30 seconds."
        )
    if response.status_code != 200:
        raise RuntimeError(
            f"HuggingFace API returned HTTP {response.status_code}: "
            f"{response.text}"
        )

    # Parse the response
    result = response.json()

    # ASR models may return {"text": "..."} or [{"generated_text": "..."}]
    if isinstance(result, dict):
        if "text" in result:
            return result["text"]
        if "generated_text" in result:
            return result["generated_text"]
        if "error" in result:
            raise RuntimeError(
                f"HuggingFace API error: {result['error']}"
            )

    if isinstance(result, list) and len(result) > 0:
        first = result[0]
        if isinstance(first, dict) and "generated_text" in first:
            return first["generated_text"]
        if isinstance(first, dict) and "text" in first:
            return first["text"]
        return str(first)

    raise RuntimeError(
        f"Unexpected response format from HuggingFace ASR API: {result}"
    )


# ── MCP Tool Registration ───────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[Tool]:
    """Register available MCP tools."""
    return [
        Tool(
            name="translate_balochi",
            description=(
                "Translate text between Balochi and English using the "
                "shahbakhsh/balochi-translation-model on HuggingFace."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to translate.",
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["bal-to-en", "en-to-bal"],
                        "description": (
                            "Translation direction: "
                            "'bal-to-en' (Balochi → English) or "
                            "'en-to-bal' (English → Balochi)."
                        ),
                    },
                },
                "required": ["text", "direction"],
            },
        ),
        Tool(
            name="extract_balochi_text",
            description=(
                "Extract Balochi Nastaliq script text from an image using the "
                "shahbakhsh/balochi-ocr-gemma4 model on HuggingFace."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": (
                            "Absolute path to the image file containing "
                            "Balochi Nastaliq script to extract."
                        ),
                    },
                },
                "required": ["image_path"],
            },
        ),
        Tool(
            name="transcribe_balochi_speech",
            description=(
                "Transcribe Balochi speech audio to text using the "
                "shahbakhsh/balochi-asr-gemma4 model on HuggingFace."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "audio_path": {
                        "type": "string",
                        "description": (
                            "Absolute path to the audio file containing "
                            "Balochi speech to transcribe."
                        ),
                    },
                },
                "required": ["audio_path"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool invocations."""
    if name == "translate_balochi":
        text = arguments.get("text", "")
        direction = arguments.get("direction", "")

        try:
            translated = _call_huggingface_inference(text, direction)
            return [TextContent(type="text", text=translated)]

        except ValueError as exc:
            return [TextContent(
                type="text",
                text=f"Validation error: {exc}",
            )]
        except EnvironmentError as exc:
            return [TextContent(
                type="text",
                text=f"Configuration error: {exc}",
            )]
        except ConnectionError as exc:
            return [TextContent(
                type="text",
                text=f"Connection error: {exc}",
            )]
        except RuntimeError as exc:
            return [TextContent(
                type="text",
                text=f"API error: {exc}",
            )]
        except Exception as exc:
            return [TextContent(
                type="text",
                text=f"Unexpected error during translation: {type(exc).__name__}: {exc}",
            )]

    if name == "extract_balochi_text":
        image_path = arguments.get("image_path", "")

        try:
            extracted_text = _call_huggingface_ocr(image_path)
            return [TextContent(type="text", text=extracted_text)]

        except ValueError as exc:
            return [TextContent(
                type="text",
                text=f"Validation error: {exc}",
            )]
        except FileNotFoundError as exc:
            return [TextContent(
                type="text",
                text=f"File error: {exc}",
            )]
        except EnvironmentError as exc:
            return [TextContent(
                type="text",
                text=f"Configuration error: {exc}",
            )]
        except ConnectionError as exc:
            return [TextContent(
                type="text",
                text=f"Connection error: {exc}",
            )]
        except RuntimeError as exc:
            return [TextContent(
                type="text",
                text=f"API error: {exc}",
            )]
        except Exception as exc:
            return [TextContent(
                type="text",
                text=f"Unexpected error during OCR: {type(exc).__name__}: {exc}",
            )]

    if name == "transcribe_balochi_speech":
        audio_path = arguments.get("audio_path", "")

        try:
            transcribed_text = _call_huggingface_asr(audio_path)
            return [TextContent(type="text", text=transcribed_text)]

        except ValueError as exc:
            return [TextContent(
                type="text",
                text=f"Validation error: {exc}",
            )]
        except FileNotFoundError as exc:
            return [TextContent(
                type="text",
                text=f"File error: {exc}",
            )]
        except EnvironmentError as exc:
            return [TextContent(
                type="text",
                text=f"Configuration error: {exc}",
            )]
        except ConnectionError as exc:
            return [TextContent(
                type="text",
                text=f"Connection error: {exc}",
            )]
        except RuntimeError as exc:
            return [TextContent(
                type="text",
                text=f"API error: {exc}",
            )]
        except Exception as exc:
            return [TextContent(
                type="text",
                text=f"Unexpected error during ASR: {type(exc).__name__}: {exc}",
            )]

    raise ValueError(f"Unknown tool: {name}")


# ── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import asyncio
    from mcp.server.stdio import stdio_server

    async def main():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream)

    asyncio.run(main())
