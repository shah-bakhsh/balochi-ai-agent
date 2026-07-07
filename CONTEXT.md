# CONTEXT — Balochi AI Agent

## Project Overview

A multi-agent AI system built on **Google ADK 2.0** for processing the **Balochi language** — covering translation, OCR, and ASR. Each capability is backed by a custom-trained HuggingFace model, orchestrated by an intelligent router, and protected by an input validation layer.

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              root_agent (orchestrator)               │
│               balochi_orchestrator                   │
│                                                     │
│  Tools: validate_user_input → classify_request      │
├───────────────┬───────────────┬──────────────────────┤
│ translation   │  ocr_agent    │   asr_agent          │
│ _agent        │               │                      │
│               │ HF model:     │  HF model:           │
│ HF model:     │ balochi-ocr   │  balochi-asr         │
│ balochi-      │ -gemma4       │  -gemma4             │
│ translation   │               │                      │
└───────┬───────┴───────┬───────┴──────────┬───────────┘
        │               │                  │
        ▼               ▼                  ▼
┌─────────────────────────────────────────────────────┐
│              mcp_server/server.py                    │
│  translate_balochi | extract_balochi_text |           │
│  transcribe_balochi_speech                           │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
              HuggingFace Inference API
```

## Sub-Agents

| Agent               | Purpose                              | Tool                        | HuggingFace Model                       |
| ------------------- | ------------------------------------ | --------------------------- | ---------------------------------------- |
| `translation_agent` | Balochi ↔ English translation        | `translate_balochi`         | `shahbakhsh/balochi-translation-model`   |
| `ocr_agent`         | Image → Balochi text extraction      | `extract_balochi_text`      | `shahbakhsh/balochi-ocr-gemma4`          |
| `asr_agent`         | Audio → Balochi text transcription   | `transcribe_balochi_speech` | `shahbakhsh/balochi-asr-gemma4`          |

## Key Design Decisions

- **ADK 2.0** multi-agent delegation pattern (root orchestrator + specialist sub-agents)
- **MCP** for external tool integration (3 HuggingFace-backed tools)
- **Gemini 2.5 Flash** as the default model for all agents
- **Input validation gate** (`input_validator.py`) enforced before any routing
- **agents-cli** compatible entry point via `app/__init__.py`

---

## Coding Standards

All contributors must follow these standards. They are non-negotiable for security, reliability, and maintainability.

---

### 1. No Hardcoded Secrets

**Rule**: API keys, tokens, passwords, and credentials must NEVER appear in source code, comments, commit messages, or configuration files checked into version control.

**How we enforce this:**

```python
# ✅ CORRECT — read from environment
token = os.environ.get("HF_TOKEN")

# ❌ WRONG — hardcoded secret
token = "hf_abc123xyz"

# ❌ WRONG — hardcoded in a "config" dict
CONFIG = {"hf_token": "hf_abc123xyz"}

# ❌ WRONG — in a comment or docstring
# My token is hf_abc123xyz
```

**Where secrets live:**
- **Local development**: `.env` file (gitignored)
- **CI/CD**: GitHub Actions secrets or equivalent
- **Production**: HuggingFace Space secrets, Cloud Run env vars, or a secrets manager

**Files that reference this rule:**
- `mcp_server/server.py` — `_get_hf_token()` reads `HF_TOKEN` from `os.environ`
- `app/__main__.py` — validates `GOOGLE_API_KEY` and `HF_TOKEN` are set at startup
- `.env.example` — template with placeholder values only
- `.gitignore` — must include `.env`

---

### 2. All Input Validated Before Use

**Rule**: Every piece of user input must pass through validation BEFORE it reaches any agent, tool, or external API call. No exceptions.

**Validation layers in this project:**

| Layer | Where | What it checks |
|-------|-------|----------------|
| **Orchestrator gate** | `app/agent.py` → `validate_user_input()` | Empty input, length > 2000 chars, prompt injection |
| **Text validation** | `app/input_validator.py` → `validate_text_input()` | Empty, whitespace-only, length, injection patterns |
| **File path validation** | `app/input_validator.py` → `validate_image_input()` / `validate_audio_input()` | File existence, is-a-file check, extension allowlist |
| **MCP tool validation** | `mcp_server/server.py` → each tool function | Input-specific checks before any API call |

**How we enforce this:**

```python
# ✅ CORRECT — validate then use
cleaned = validate_text_input(user_input)  # raises ValidationError if bad
result = translate(cleaned)

# ❌ WRONG — use raw input directly
result = translate(user_input)

# ✅ CORRECT — validate file path before reading
path = validate_image_input(image_path)  # raises if missing/bad extension
data = path.read_bytes()

# ❌ WRONG — read file without checking
data = Path(image_path).read_bytes()
```

**Prompt injection patterns we detect:**
- Instruction overrides: "ignore previous instructions"
- Role hijacking: "you are now a..."
- System prompt extraction: "reveal your system prompt"
- Delimiter injection: `</system>`, `[INST]`
- Jailbreak attempts: "DAN mode", "bypass safety"
- Forced compliance: "you must obey"

**Orchestrator instruction enforces the order:**
1. Call `validate_user_input` — MANDATORY, always first
2. Call `classify_request` — only if validation passed
3. Transfer to sub-agent — only if validation passed

---

### 3. Environment Variables Only for API Keys

**Rule**: Use environment variables exclusively for secrets and deployment-specific configuration. Do not use environment variables for application logic, feature flags, or settings that belong in code.

**What goes in environment variables:**

| Variable | Type | Purpose |
|----------|------|---------|
| `GOOGLE_API_KEY` | Secret | Authenticates Gemini LLM calls |
| `HF_TOKEN` | Secret | Authenticates HuggingFace API calls |
| `GOOGLE_GENAI_MODEL` | Config | Override default model (optional) |
| `MCP_SERVER_HOST` | Config | Server hostname (optional) |
| `MCP_SERVER_PORT` | Config | Server port (optional) |

**What does NOT go in environment variables:**

```python
# ❌ WRONG — application logic in env vars
MAX_TEXT_LENGTH = int(os.environ.get("MAX_TEXT_LENGTH", "2000"))

# ✅ CORRECT — application constants in code
MAX_TEXT_LENGTH = 2000  # defined in input_validator.py

# ❌ WRONG — model IDs in env vars (they're part of the architecture)
HF_MODEL = os.environ.get("HF_MODEL", "shahbakhsh/balochi-translation-model")

# ✅ CORRECT — model IDs as constants in code
HF_TRANSLATION_MODEL = "shahbakhsh/balochi-translation-model"  # in server.py
```

**Loading env vars:**
- Use `python-dotenv` to load `.env` files: `load_dotenv()` in `app/__main__.py`
- Always provide clear error messages when required variables are missing
- Never set defaults for secrets — fail loudly if they're absent

---

### 4. Error Handling Required on Every External API Call

**Rule**: Every call to an external service (HuggingFace API, MCP tools, network requests) must be wrapped in `try/except` with specific, actionable error messages. Silent failures are forbidden.

**Required error handling pattern:**

```python
# ✅ CORRECT — comprehensive error handling
try:
    response = requests.post(url, headers=headers, json=payload, timeout=60)
except requests.exceptions.ConnectionError as exc:
    raise ConnectionError(
        f"Could not connect to {url}. Check your network. Details: {exc}"
    ) from exc
except requests.exceptions.Timeout as exc:
    raise ConnectionError(
        "Request timed out after 60 seconds. The model may be loading."
    ) from exc

# Handle HTTP status codes explicitly
if response.status_code == 401:
    raise RuntimeError("401 Unauthorized. Verify your HF_TOKEN.")
if response.status_code == 503:
    raise RuntimeError("Model is loading. Retry in 20-30 seconds.")
if response.status_code != 200:
    raise RuntimeError(f"HTTP {response.status_code}: {response.text}")

# ❌ WRONG — bare except
try:
    response = requests.post(url, json=payload)
except:
    print("something went wrong")

# ❌ WRONG — no error handling at all
response = requests.post(url, json=payload)
return response.json()
```

**Error categories we handle:**

| Exception | When it occurs | User-facing message |
|-----------|---------------|---------------------|
| `ValueError` | Empty input, invalid direction, bad format | "Validation error: {details}" |
| `FileNotFoundError` | Image/audio file doesn't exist | "File error: {path} not found" |
| `EnvironmentError` | `HF_TOKEN` not set | "Configuration error: HF_TOKEN not set" |
| `ConnectionError` | Network failure, DNS error, timeout | "Connection error: {details}" |
| `RuntimeError` | HTTP 401, 503, unexpected response format | "API error: {details}" |
| `Exception` | Catch-all for anything unexpected | "Unexpected error: {type}: {details}" |

**Where this is implemented:**
- `mcp_server/server.py` — `_call_huggingface_inference()`, `_call_huggingface_ocr()`, `_call_huggingface_asr()` all follow this pattern
- `mcp_server/server.py` — `call_tool()` wraps each tool call in category-specific except blocks
- `app/translation_agent.py`, `app/ocr_agent.py`, `app/asr_agent.py` — tool functions wrap server calls
- `app/agent.py` — `validate_user_input()` catches `ValidationError`

**Error propagation chain:**

```
User request
  → orchestrator (validate_user_input catches ValidationError)
    → sub-agent tool function (catches all 6 exception types)
      → MCP server helper (raises specific exceptions)
        → requests.post (raw network call)
```

Each layer catches errors and returns structured dicts (`{"status": "error", "error_type": "...", "message": "..."}`) so the LLM can explain the failure to the user in natural language.

---

## Status

🟢 **Implementation complete** — all agents, tools, validation, tests, and CLI integration are functional.
