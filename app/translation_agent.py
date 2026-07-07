"""
Translation sub-agent for Balochi ↔ English.

Uses the translate_balochi tool (backed by shahbakhsh/balochi-translation-model
on HuggingFace) to perform bidirectional translation.
"""

from google.adk.agents import Agent

from mcp_server.server import _call_huggingface_inference


# ── Tool function exposed to the ADK agent ───────────────────────────────────

def translate_balochi(text: str, direction: str) -> dict:
    """Translate text between Balochi and English.

    Args:
        text: The text to translate.
        direction: Translation direction — either "bal-to-en" (Balochi to English)
                   or "en-to-bal" (English to Balochi).

    Returns:
        A dict with the translation result or error details.
    """
    try:
        translated = _call_huggingface_inference(text, direction)
        return {
            "status": "success",
            "source_text": text,
            "direction": direction,
            "translated_text": translated,
        }
    except ValueError as exc:
        return {"status": "error", "error_type": "validation", "message": str(exc)}
    except EnvironmentError as exc:
        return {"status": "error", "error_type": "configuration", "message": str(exc)}
    except ConnectionError as exc:
        return {"status": "error", "error_type": "connection", "message": str(exc)}
    except RuntimeError as exc:
        return {"status": "error", "error_type": "api", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "error_type": "unexpected", "message": f"{type(exc).__name__}: {exc}"}


# ── Agent definition ─────────────────────────────────────────────────────────

TRANSLATION_INSTRUCTION = """\
You are a Balochi–English translation specialist powered by the \
shahbakhsh/balochi-translation-model.

## Your capabilities
- Translate **Balochi → English** (direction: "bal-to-en")
- Translate **English → Balochi** (direction: "en-to-bal")

## How to handle requests
1. Detect whether the user wants Balochi-to-English or English-to-Balochi.
   - If the input text is in Balochi script, use direction "bal-to-en".
   - If the input text is in English, use direction "en-to-bal".
   - If the user explicitly states a direction, follow their instruction.
2. Call the `translate_balochi` tool with the text and direction.
3. Present the result in a clean, readable format:

   **Original (source language):**
   > source text

   **Translation (target language):**
   > translated text

## Error handling
- If the tool returns an error, explain the issue clearly and suggest next steps.
- Never fabricate translations — only return results from the model.

## Tone
Be helpful, concise, and respectful of the Balochi language and culture.
"""

translation_agent = Agent(
    name="translation_agent",
    model="gemini-2.5-flash",
    description=(
        "Translates text between Balochi and English. "
        "Accepts a piece of text and a direction (bal-to-en or en-to-bal) "
        "and returns the translation."
    ),
    instruction=TRANSLATION_INSTRUCTION,
    tools=[translate_balochi],
)
