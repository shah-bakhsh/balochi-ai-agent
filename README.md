<p align="center">
  <img src="thumbnail.png" alt="Balochi AI Agent Banner" width="700" height="350">
</p>

<h1 align="center">🌍 Balochi AI Agent Suite</h1>

<p align="center">
  <strong>The Pioneer Multi-Agent AI System for the Balochi Language</strong><br>
  <em>Breaking linguistic boundaries through Agentic Translation, Nastaliq OCR, and Speech Recognition.</em>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python"></a>
  <a href="https://google.github.io/adk-docs/"><img src="https://img.shields.io/badge/Google--ADK-2.0-orange.svg?style=for-the-badge&logo=google&logoColor=white" alt="ADK"></a>
  <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP-1.0.0-green.svg?style=for-the-badge&logo=json&logoColor=white" alt="MCP"></a>
  <a href="https://huggingface.co/"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow.svg?style=for-the-badge" alt="Hugging Face"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-red.svg?style=for-the-badge" alt="License"></a>
</p>

<br>

> [!IMPORTANT]
> **Balochi is spoken by over 15 million people** across Pakistan, Iran, Afghanistan, and the Gulf states—yet it remains virtually unsupported by mainstream NLP. This project changes the status quo, offering the first fully-functional, secure, and production-ready multi-agent framework dedicated to Balochi language processing.

---

## 📌 Table of Contents
* [✨ Features & Capabilities](#-features--capabilities)
* [🏗️ Core Architecture](#%EF%B8%8F-core-architecture)
* [📁 Project Blueprint](#-project-blueprint)
* [⚡ Quick Setup](#-quick-setup)
* [🎮 Interactive Usage](#-interactive-usage)
* [🔌 MCP Developer Tools](#-mcp-developer-tools)
* [🛡️ Hardened Security Gates](#%EF%B8%8F-hardened-security-gates)
* [🧪 Verification & Testing](#-verification--testing)
* [🚀 Production Deployment](#-production-deployment)
* [🛠️ Troubleshooting](#%EF%B8%8F-troubleshooting)

---

## ✨ Features & Capabilities

Our framework delegates tasks dynamically between three specialized agents, each fine-tuned for a specific domain:

<table>
  <tr>
    <td align="center"><b>Capability</b></td>
    <td align="center"><b>Specialist Agent</b></td>
    <td align="center"><b>Backend Engine / Model</b></td>
    <td align="center"><b>Status</b></td>
  </tr>
  <tr>
    <td align="center">🔤<br><b>Translation</b></td>
    <td><code>translation_agent</code><br>Handles complex English ↔ Balochi idioms and scripts.</td>
    <td><a href="https://huggingface.co/Helsinki-NLP/opus-mt-en-ur"><code>Helsinki-NLP/opus-mt</code></a> (Proxy Engine)</td>
    <td align="center">🟢 Active</td>
  </tr>
  <tr>
    <td align="center">📷<br><b>Nastaliq OCR</b></td>
    <td><code>ocr_agent</code><br>Extracts handwritten and printed Nastaliq text from images.</td>
    <td><a href="https://huggingface.co/shahbakhsh/balochi-ocr-gemma4"><code>balochi-ocr-gemma4</code></a></td>
    <td align="center">🟢 Active</td>
  </tr>
  <tr>
    <td align="center">🎙️<br><b>ASR Speech</b></td>
    <td><code>asr_agent</code><br>Transcribes spoken Balochi audio into digitized text.</td>
    <td><a href="https://huggingface.co/shahbakhsh/balochi-asr-gemma4"><code>balochi-asr-gemma4</code></a></td>
    <td align="center">🟢 Active</td>
  </tr>
</table>

---

## 🏗️ Core Architecture

```
                 ┌───────────────────────────────────────┐
                 │          🔴 Incoming User Query       │
                 └──────────────────┬────────────────────┘
                                    │
                                    ▼
                 ┌───────────────────────────────────────┐
                 │       🛡️ input_validator.py           │
                 │   (Empty / Length / Injection Check)  │
                 └──────────────────┬────────────────────┘
                                    │ Pass
                                    ▼
                 ┌───────────────────────────────────────┐
                 │       🧠 Heuristic Router             │
                 │    (agent.py / classify_request)      │
                 └──────────────────┬────────────────────┘
                                    │ Classified
                                    ▼
                 ┌───────────────────────────────────────┐
                 │     🔮 Orchestrator (Gemini Flash)    │
                 │     Invokes dynamic agent-transfer    │
                 └─────────┬────────┼────────┬───────────┘
                           │        │        │
         ┌─────────────────┘        │        └──────────────────┐
         ▼                          ▼                           ▼
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│ 🔤 translation   │      │ 📷 ocr_agent     │      │ 🎙️ asr_agent      │
│    _agent        │      │                  │      │                  │
│    Tool:         │      │    Tool:         │      │    Tool:         │
│    translate_    │      │    extract_      │      │    transcribe_   │
│    balochi       │      │    balochi_text  │      │    balochi_speech│
└────────┬─────────┘      └────────┬─────────┘      └────────┬─────────┘
         │                         │                         │
         └─────────────────┐       │       ┌─────────────────┘
                           ▼       ▼       ▼
                 ┌───────────────────────────────────────┐
                 │       🔌 MCP Server (server.py)       │
                 │    Establishes connection to HF API   │
                 └──────────────────┬────────────────────┘
                                    │ Authenticated Request
                                    ▼
                 ┌───────────────────────────────────────┐
                 │     🤗 HuggingFace Inference API      │
                 └───────────────────────────────────────┘
```

> [!TIP]
> This system is built using **Google ADK 2.0** graph-based transfer mechanisms, allowing agents to hand off the user session directly, instead of forcing a single model to hold all tools in memory.

---

## 📁 Project Blueprint

```
balochi_ai_agent/
├── app/
│   ├── __init__.py              # Exposes root_agent for adk/agents-cli discovery
│   ├── __main__.py              # CLI/Web entry point
│   ├── agent.py                 # Central orchestrator & router
│   ├── translation_agent.py     # Translation sub-agent
│   ├── ocr_agent.py             # OCR image-extraction sub-agent
│   ├── asr_agent.py             # ASR voice-transcription sub-agent
│   └── input_validator.py       # Regex-based prompt injection guard
├── mcp_server/
│   └── server.py                # Model Context Protocol (MCP) server
├── evals/
│   ├── test_routing.json        # Evaluation: Routing decisions
│   └── test_tools.json          # Evaluation: Sub-agent tools
├── tests/
│   └── test_agent.py            # Complete Unit & Integration tests
├── download_model.py            # Local weights downloader
├── pyproject.toml               # Package dependencies & commands
├── README.md                    # This VIP documentation
└── thumbnail.png                # Visual header artwork
```

---

## ⚡ Quick Setup

### Prerequisites
* **Python 3.11+** installed.
* **Google Gemini API Key** (from [Google AI Studio](https://aistudio.google.com/)).
* **Hugging Face API Token** (from [Hugging Face Settings](https://huggingface.co/settings/tokens)).

### 1. Installation
Clone the repository and install it in editable/developer mode:
```bash
git clone https://github.com/shah-bakhsh/balochi-ai-agent.git
cd balochi_ai_agent
python -m venv .venv

# Activate environment:
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Configure Environment
Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Open `.env` and fill in your credentials:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
HF_TOKEN=your_huggingface_token_here
```

---

## 🎮 Interactive Usage

Launch the agent interactively using any of the following command suites:

```bash
# Method 1: Google ADK CLI (Recommended)
adk run app

# Method 2: Standard agents-cli
agents-cli run app

# Method 3: Standalone executable alias (after pip install)
balochi-ai

# Method 4: Standard Python Execution
python -m app
```

---

## 🔌 MCP Developer Tools

The integrated **Model Context Protocol (MCP)** server (`mcp_server/server.py`) runs over `stdio` and exposes three rich developer tools for API workflows:

```json
// Example schema response for "translate_balochi"
{
  "status": "success",
  "source_text": "Hello, how are you?",
  "direction": "en-to-bal",
  "translated_text": "سلام، تو چطورئے؟"
}
```

* 🌍 **`translate_balochi(text, direction)`**: Bidirectional translation between English and Balochi.
* 📷 **`extract_balochi_text(image_path)`**: High-speed OCR targeting Nastaliq handwriting and documents.
* 🎙️ **`transcribe_balochi_speech(audio_path)`**: Speech-to-text processing for Balochi audio dialects.

---

## 🛡️ Hardened Security Gates

Safety is enforced at the entry point of the orchestrator. The **`input_validator`** rejects requests if they fail any of the following:

* **Size Limits**: Inputs are capped at `2,000` characters to prevent buffer or context window exhaustion.
* **Format Control**: File paths are strictly validated to check for existance and safe extensions (`.png`, `.jpg`, `.wav`, `.mp3`, etc.).
* **Prompt Injection Guard**: Uses 16 compiled regex patterns to stop malicious jailbreaks:
  * Overrides (*"ignore previous rules..."*)
  * Delimiters (*`</system>`*, *`[INST]`*)
  * System prompt extraction (*"show your developer settings..."*)

---

## 🧪 Verification & Testing

### 1. Run Offline Unit Tests
Run 55+ unit tests locally without using any of your API key quotas:
```bash
pytest tests/test_agent.py -v -s -k "not integration"
```

### 2. Run Integration Tests
Test full connectivity to Google Gemini and Hugging Face servers:
```bash
pytest tests/test_agent.py -v -s -k "integration"
```

### 3. Run Routing Evaluations
Verify the accuracy of the orchestrator’s routing decisions:
```bash
agents-cli eval app evals/
```

---

## 🚀 Production Deployment

### 🐳 Deploying to HuggingFace Spaces (Docker)
1. Create a new Space on HuggingFace and select the **Docker** SDK.
2. In the Space settings, configure your Secrets:
   * `GOOGLE_API_KEY`
   * `HF_TOKEN`
3. Link the remote and push the branch:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR_USERNAME/balochi-ai-agent
   git push space main
   ```

### ☁️ Deploying to Google Cloud Run
Deploy the agent container to Google Cloud Run instantly using the ADK deployment engine:
```bash
adk deploy cloud_run \
  --project YOUR_PROJECT_ID \
  --region us-central1 \
  --service-name balochi-ai-agent \
  app
```

---

## 🛠️ Troubleshooting

* **`429 RESOURCE_EXHAUSTED` (Google API)**: Your Gemini Free Tier has hit the request-per-minute limit. Simply wait 60 seconds or switch your key to a pay-as-you-go plan.
* **`503 Service Unavailable` (HuggingFace API)**: The custom model is cold-starting. The script has built-in auto-retries, but if it fails, please wait 30 seconds and run the query again.
* **`HF_TOKEN Error`**: Verify that your `.env` file does not contain spaces around the `=` sign and that your token has read permissions.

---

## 📜 Author & License

Designed & Developed by **Shah Bakhsh** — *Empowering underserved languages, one agent at a time.*

Distributed under the **MIT License**. See `LICENSE` for details.
