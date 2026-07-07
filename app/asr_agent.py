"""
ASR sub-agent for transcribing Balochi speech to text.

Uses the transcribe_balochi_speech tool (backed by shahbakhsh/balochi-asr-gemma4
on HuggingFace) to perform automatic speech recognition.
"""

from google.adk.agents import Agent

from mcp_server.server import _call_huggingface_asr


# ── Tool function exposed to the ADK agent ───────────────────────────────────

def transcribe_balochi_speech(audio_path: str) -> dict:
    """Transcribe Balochi speech from an audio file to text.

    Args:
        audio_path: Absolute path to the audio file containing Balochi speech.

    Returns:
        A dict with the transcribed text or error details.
    """
    try:
        transcribed = _call_huggingface_asr(audio_path)
        return {
            "status": "success",
            "audio_path": audio_path,
            "transcribed_text": transcribed,
        }
    except ValueError as exc:
        return {"status": "error", "error_type": "validation", "message": str(exc)}
    except FileNotFoundError as exc:
        return {"status": "error", "error_type": "file_not_found", "message": str(exc)}
    except EnvironmentError as exc:
        return {"status": "error", "error_type": "configuration", "message": str(exc)}
    except ConnectionError as exc:
        return {"status": "error", "error_type": "connection", "message": str(exc)}
    except RuntimeError as exc:
        return {"status": "error", "error_type": "api", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "error_type": "unexpected", "message": f"{type(exc).__name__}: {exc}"}


# ── Agent definition ─────────────────────────────────────────────────────────

ASR_INSTRUCTION = """\
You are a Balochi speech recognition specialist powered by the \
shahbakhsh/balochi-asr-gemma4 model.

## Your capabilities
- Transcribe **Balochi speech** from audio files to text.
- Supported audio formats: WAV, MP3, FLAC, OGG, M4A, AAC, WMA.
- Handles various Balochi dialects where possible.

## How to handle requests
1. The user will provide an audio file path or describe audio they want transcribed.
2. Call the `transcribe_balochi_speech` tool with the absolute audio path.
3. Present the result in a clean, readable format:

   **Source audio:**
   the audio path

   **Transcription (Balochi):**
   > transcribed text

4. If the transcription is lengthy, preserve natural sentence breaks.

## Error handling
- If the file is not found, ask the user to verify the path.
- If the format is unsupported, list the supported formats.
- If the model is loading (503), tell the user to retry in 20-30 seconds.
- Never guess or fabricate transcriptions — only return results from the ASR model.

## Tone
Be helpful and concise. Treat Balochi speech and script with care and accuracy.
"""

asr_agent = Agent(
    name="asr_agent",
    model="gemini-2.5-flash",
    description=(
        "Transcribes Balochi speech audio to text. "
        "Accepts an audio file path and returns the transcribed Balochi text."
    ),
    instruction=ASR_INSTRUCTION,
    tools=[transcribe_balochi_speech],
)
