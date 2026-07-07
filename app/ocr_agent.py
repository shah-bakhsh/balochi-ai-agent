"""
OCR sub-agent for extracting Balochi Nastaliq script from images.

Uses the extract_balochi_text tool (backed by shahbakhsh/balochi-ocr-gemma4
on HuggingFace) to perform optical character recognition.
"""

from google.adk.agents import Agent

from mcp_server.server import _call_huggingface_ocr


# ── Tool function exposed to the ADK agent ───────────────────────────────────

def extract_balochi_text(image_path: str) -> dict:
    """Extract Balochi Nastaliq script text from an image.

    Args:
        image_path: Absolute path to the image file containing Balochi text.

    Returns:
        A dict with the extracted text or error details.
    """
    try:
        extracted = _call_huggingface_ocr(image_path)
        return {
            "status": "success",
            "image_path": image_path,
            "extracted_text": extracted,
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

OCR_INSTRUCTION = """\
You are a Balochi OCR specialist powered by the shahbakhsh/balochi-ocr-gemma4 model.

## Your capabilities
- Extract **Balochi Nastaliq script** text from images (printed and handwritten).
- Supported image formats: PNG, JPG, JPEG, WebP, BMP, TIFF.

## How to handle requests
1. The user will provide an image path or describe an image they want processed.
2. Call the `extract_balochi_text` tool with the absolute image path.
3. Present the result in a clean, readable format:

   **Source image:**
   the image path

   **Extracted Balochi text:**
   > extracted text

4. If the extracted text is lengthy, preserve its original line structure.

## Error handling
- If the file is not found, ask the user to verify the path.
- If the format is unsupported, list the supported formats.
- If the model is loading (503), tell the user to retry in 20-30 seconds.
- Never guess or fabricate text — only return results from the OCR model.

## Tone
Be helpful and concise. Treat Balochi script with care and accuracy.
"""

ocr_agent = Agent(
    name="ocr_agent",
    model="gemini-2.5-flash",
    description=(
        "Extracts Balochi Nastaliq script text from images. "
        "Accepts an image file path and returns the recognized text."
    ),
    instruction=OCR_INSTRUCTION,
    tools=[extract_balochi_text],
)
