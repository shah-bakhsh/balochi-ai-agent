"""
FastAPI Web Server for local deployment of the Balochi AI Agent.
Exposes REST endpoints for the orchestrator and individual tools,
and serves a premium interactive web UI.
"""

import os
import sys
import shutil
import tempfile
import asyncio
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

# Ensure env variables are loaded
from dotenv import load_dotenv
load_dotenv()

# Import the agent and tool components
from app.agent import root_agent
from app.translation_agent import translate_balochi
from app.ocr_agent import extract_balochi_text
from app.asr_agent import transcribe_balochi_speech
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

app = FastAPI(title="Balochi AI Agent Web Interface")

# Initialize the ADK runner for the orchestrator agent
runner = Runner(
    agent=root_agent,
    app_name="balochi_ai_web",
    session_service=InMemorySessionService(),
)

# Active sessions store
sessions = {}

async def get_or_create_session(user_id: str):
    if user_id not in sessions:
        session = await runner.session_service.create_session(
            app_name="balochi_ai_web",
            user_id=user_id,
        )
        sessions[user_id] = session
    return sessions[user_id]

# Request models
class TranslateRequest(BaseModel):
    text: str
    direction: str

class AgentRequest(BaseModel):
    query: str
    user_id: str = "default_user"

# HTML Template with premium CSS and JS
HTML_CONTENT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Balochi AI — Intelligent Language Agent</title>
    <meta name="description" content="The first multi-agent AI system for Balochi language — translation, OCR, and speech recognition powered by ADK 2.0">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap" rel="stylesheet">
    <style>
        /* ═══════════════════════════════════════════════════════════════
           DESIGN SYSTEM — Premium AI Agent Interface
           ═══════════════════════════════════════════════════════════════ */
        :root {
            --bg-deep: #06080f;
            --bg-surface: #0c1021;
            --bg-elevated: #121829;
            --bg-card: rgba(16, 22, 40, 0.65);
            --bg-input: rgba(12, 16, 33, 0.8);
            --border-subtle: rgba(255, 255, 255, 0.06);
            --border-default: rgba(255, 255, 255, 0.1);
            --border-hover: rgba(255, 255, 255, 0.18);
            --accent-primary: #6366f1;
            --accent-primary-light: #818cf8;
            --accent-glow: rgba(99, 102, 241, 0.25);
            --accent-secondary: #06b6d4;
            --accent-secondary-glow: rgba(6, 182, 212, 0.2);
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #f43f5e;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --text-inverse: #0f172a;
            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 16px;
            --radius-xl: 20px;
            --radius-2xl: 24px;
            --shadow-sm: 0 1px 2px rgba(0,0,0,0.3);
            --shadow-md: 0 4px 16px rgba(0,0,0,0.4);
            --shadow-lg: 0 8px 32px rgba(0,0,0,0.5);
            --shadow-glow: 0 0 40px var(--accent-glow);
            --transition-fast: 150ms cubic-bezier(0.4, 0, 0.2, 1);
            --transition-normal: 250ms cubic-bezier(0.4, 0, 0.2, 1);
            --transition-slow: 400ms cubic-bezier(0.4, 0, 0.2, 1);
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        *::-webkit-scrollbar { width: 6px; }
        *::-webkit-scrollbar-track { background: transparent; }
        *::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }
        *::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.2); }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-deep);
            color: var(--text-primary);
            min-height: 100vh;
            overflow: hidden;
        }

        /* ── Animated Background ─────────────────────────────────────── */
        .bg-mesh {
            position: fixed; inset: 0; z-index: 0; pointer-events: none;
            overflow: hidden;
        }
        .bg-mesh .orb {
            position: absolute; border-radius: 50%; filter: blur(80px);
            animation: orbFloat 20s ease-in-out infinite;
        }
        .bg-mesh .orb-1 {
            width: 600px; height: 600px; top: -10%; left: -5%;
            background: radial-gradient(circle, rgba(99,102,241,0.15), transparent 70%);
            animation-duration: 25s;
        }
        .bg-mesh .orb-2 {
            width: 500px; height: 500px; bottom: -10%; right: -5%;
            background: radial-gradient(circle, rgba(6,182,212,0.12), transparent 70%);
            animation-duration: 30s; animation-delay: -5s;
        }
        .bg-mesh .orb-3 {
            width: 400px; height: 400px; top: 40%; left: 50%;
            background: radial-gradient(circle, rgba(139,92,246,0.08), transparent 70%);
            animation-duration: 22s; animation-delay: -10s;
        }
        @keyframes orbFloat {
            0%, 100% { transform: translate(0, 0) scale(1); }
            25% { transform: translate(30px, -40px) scale(1.05); }
            50% { transform: translate(-20px, 20px) scale(0.95); }
            75% { transform: translate(40px, 30px) scale(1.02); }
        }

        /* ── Grid Background ─────────────────────────────────────────── */
        .bg-grid {
            position: fixed; inset: 0; z-index: 0; pointer-events: none;
            background-image: 
                linear-gradient(rgba(255,255,255,0.02) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255,255,255,0.02) 1px, transparent 1px);
            background-size: 60px 60px;
            mask-image: radial-gradient(ellipse 80% 60% at 50% 50%, black 40%, transparent 100%);
        }

        /* ── App Layout ──────────────────────────────────────────────── */
        .app-wrapper {
            position: relative; z-index: 1;
            display: flex; height: 100vh;
        }

        /* ── Sidebar ─────────────────────────────────────────────────── */
        .sidebar {
            width: 280px; min-width: 280px;
            background: rgba(10, 14, 28, 0.85);
            border-right: 1px solid var(--border-subtle);
            display: flex; flex-direction: column;
            backdrop-filter: blur(20px);
        }
        .sidebar-header {
            padding: 1.5rem;
            border-bottom: 1px solid var(--border-subtle);
        }
        .logo-row {
            display: flex; align-items: center; gap: 0.75rem;
        }
        .logo-icon {
            width: 42px; height: 42px;
            background: linear-gradient(135deg, var(--accent-primary) 0%, #8b5cf6 100%);
            border-radius: var(--radius-md);
            display: flex; align-items: center; justify-content: center;
            font-size: 1.25rem;
            box-shadow: 0 4px 16px rgba(99,102,241,0.35);
        }
        .logo-text h1 {
            font-size: 1.1rem; font-weight: 700; letter-spacing: -0.02em;
            color: var(--text-primary); line-height: 1.2;
        }
        .logo-text span {
            font-size: 0.7rem; font-weight: 500; color: var(--text-muted);
            text-transform: uppercase; letter-spacing: 0.08em;
        }

        .sidebar-nav {
            flex: 1; padding: 1rem 0.75rem; overflow-y: auto;
        }
        .nav-label {
            font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.1em; color: var(--text-muted);
            padding: 0.5rem 0.75rem; margin-top: 0.5rem;
        }
        .nav-item {
            display: flex; align-items: center; gap: 0.75rem;
            padding: 0.7rem 0.75rem; border-radius: var(--radius-md);
            cursor: pointer; transition: all var(--transition-fast);
            color: var(--text-secondary); font-size: 0.88rem; font-weight: 500;
            border: 1px solid transparent; margin-bottom: 2px;
            position: relative; overflow: hidden;
        }
        .nav-item::before {
            content: ''; position: absolute; inset: 0;
            background: linear-gradient(135deg, var(--accent-glow), transparent);
            opacity: 0; transition: opacity var(--transition-fast);
        }
        .nav-item:hover { 
            color: var(--text-primary);
            background: rgba(255,255,255,0.04);
        }
        .nav-item.active {
            color: var(--text-primary);
            background: rgba(99,102,241,0.1);
            border-color: rgba(99,102,241,0.2);
        }
        .nav-item.active::before { opacity: 1; }
        .nav-icon {
            width: 32px; height: 32px; border-radius: var(--radius-sm);
            display: flex; align-items: center; justify-content: center;
            font-size: 1rem; position: relative; z-index: 1;
            background: rgba(255,255,255,0.04);
        }
        .nav-item.active .nav-icon {
            background: rgba(99,102,241,0.2);
        }
        .nav-item-text { position: relative; z-index: 1; }

        /* Agent Status Panel */
        .agent-status-panel {
            padding: 1rem 1rem 1.25rem;
            border-top: 1px solid var(--border-subtle);
        }
        .status-header {
            font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.1em; color: var(--text-muted);
            margin-bottom: 0.75rem;
        }
        .status-item {
            display: flex; align-items: center; justify-content: space-between;
            padding: 0.4rem 0; font-size: 0.8rem;
        }
        .status-item-name {
            display: flex; align-items: center; gap: 0.5rem;
            color: var(--text-secondary);
        }
        .status-dot {
            width: 7px; height: 7px; border-radius: 50%;
            flex-shrink: 0;
        }
        .status-dot.online {
            background: var(--accent-emerald);
            box-shadow: 0 0 8px rgba(16,185,129,0.5);
            animation: pulse-dot 2s ease-in-out infinite;
        }
        .status-dot.offline {
            background: var(--text-muted);
        }
        .status-badge {
            font-size: 0.65rem; font-weight: 600; padding: 0.15rem 0.5rem;
            border-radius: 20px; text-transform: uppercase; letter-spacing: 0.04em;
        }
        .status-badge.ready {
            background: rgba(16,185,129,0.12); color: var(--accent-emerald);
        }
        .status-badge.limited {
            background: rgba(245,158,11,0.12); color: var(--accent-amber);
        }
        @keyframes pulse-dot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.6; transform: scale(0.85); }
        }

        /* ── Main Content ────────────────────────────────────────────── */
        .main-content {
            flex: 1; display: flex; flex-direction: column;
            overflow: hidden; position: relative;
        }

        /* Top Bar */
        .top-bar {
            height: 56px; min-height: 56px;
            display: flex; align-items: center; justify-content: space-between;
            padding: 0 1.5rem;
            border-bottom: 1px solid var(--border-subtle);
            background: rgba(10,14,28,0.6);
            backdrop-filter: blur(12px);
        }
        .top-bar-title {
            font-size: 0.95rem; font-weight: 600; color: var(--text-primary);
            display: flex; align-items: center; gap: 0.5rem;
        }
        .model-badge {
            display: inline-flex; align-items: center; gap: 0.35rem;
            font-size: 0.7rem; font-weight: 600; padding: 0.25rem 0.6rem;
            border-radius: 20px; border: 1px solid var(--border-default);
            color: var(--text-secondary); background: rgba(255,255,255,0.03);
        }
        .model-badge .dot { width: 5px; height: 5px; border-radius: 50%; background: var(--accent-emerald); }

        /* ── Panels ──────────────────────────────────────────────────── */
        .panel { display: none; flex-direction: column; flex: 1; overflow: hidden; }
        .panel.active { display: flex; }

        /* ── Chat Panel ──────────────────────────────────────────────── */
        .chat-area {
            flex: 1; overflow-y: auto; padding: 2rem 0;
        }
        .chat-container {
            max-width: 780px; margin: 0 auto; padding: 0 1.5rem;
            display: flex; flex-direction: column; gap: 1.5rem;
        }
        /* Welcome Hero */
        .welcome-hero {
            text-align: center; padding: 3rem 1rem 2rem;
            animation: fadeUp 0.6s ease-out;
        }
        .welcome-hero .hero-icon {
            width: 72px; height: 72px; margin: 0 auto 1.25rem;
            background: linear-gradient(135deg, var(--accent-primary), #8b5cf6, var(--accent-secondary));
            border-radius: 22px; display: flex; align-items: center; justify-content: center;
            font-size: 2rem; box-shadow: var(--shadow-glow);
            animation: float 6s ease-in-out infinite;
        }
        .welcome-hero h2 {
            font-size: 1.6rem; font-weight: 700; letter-spacing: -0.03em;
            margin-bottom: 0.5rem;
            background: linear-gradient(135deg, #e2e8f0, #f8fafc);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .welcome-hero p {
            font-size: 0.9rem; color: var(--text-secondary);
            max-width: 460px; margin: 0 auto 1.5rem;
        }
        .quick-actions {
            display: flex; flex-wrap: wrap; gap: 0.5rem; justify-content: center;
        }
        .quick-action {
            padding: 0.5rem 1rem; border-radius: 20px;
            border: 1px solid var(--border-default); background: rgba(255,255,255,0.03);
            color: var(--text-secondary); font-size: 0.82rem; cursor: pointer;
            transition: all var(--transition-fast); font-weight: 500;
        }
        .quick-action:hover {
            border-color: var(--accent-primary); color: var(--accent-primary-light);
            background: rgba(99,102,241,0.08);
        }
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-8px); }
        }
        @keyframes fadeUp {
            from { transform: translateY(16px); opacity: 0; }
            to { transform: translateY(0); opacity: 1; }
        }

        /* Messages */
        .msg-group {
            display: flex; gap: 0.75rem; animation: fadeUp 0.35s ease-out;
        }
        .msg-group.user { flex-direction: row-reverse; }
        .msg-avatar {
            width: 32px; height: 32px; border-radius: var(--radius-sm);
            display: flex; align-items: center; justify-content: center;
            font-size: 0.85rem; flex-shrink: 0; margin-top: 2px;
        }
        .msg-avatar.agent-avatar {
            background: linear-gradient(135deg, var(--accent-primary), #8b5cf6);
            box-shadow: 0 2px 8px rgba(99,102,241,0.3);
        }
        .msg-avatar.user-avatar {
            background: linear-gradient(135deg, #1e293b, #334155);
            border: 1px solid var(--border-default);
        }
        .msg-body { max-width: 85%; }
        .msg-sender {
            font-size: 0.72rem; font-weight: 600; margin-bottom: 0.3rem;
            color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em;
        }
        .msg-group.user .msg-sender { text-align: right; }
        .msg-bubble {
            padding: 0.85rem 1.1rem; border-radius: var(--radius-lg);
            font-size: 0.9rem; line-height: 1.65; position: relative;
        }
        .msg-group.agent .msg-bubble {
            background: var(--bg-elevated);
            border: 1px solid var(--border-subtle);
            border-top-left-radius: 4px; color: var(--text-primary);
        }
        .msg-group.user .msg-bubble {
            background: linear-gradient(135deg, var(--accent-primary), #4f46e5);
            border-top-right-radius: 4px; color: white;
        }
        /* Agent thinking step */
        .msg-step {
            display: flex; align-items: center; gap: 0.5rem;
            padding: 0.5rem 0.85rem; border-radius: var(--radius-md);
            background: rgba(6,182,212,0.06); border: 1px solid rgba(6,182,212,0.12);
            font-size: 0.78rem; color: var(--accent-secondary);
            font-family: 'SF Mono', 'Fira Code', monospace;
            animation: fadeUp 0.3s ease-out; margin-bottom: 0.5rem;
        }
        .step-icon { font-size: 0.9rem; animation: spin 2s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Typing indicator */
        .typing-indicator {
            display: flex; align-items: center; gap: 4px;
            padding: 0.85rem 1.1rem;
        }
        .typing-dot {
            width: 7px; height: 7px; border-radius: 50%;
            background: var(--text-muted);
            animation: typingBounce 1.4s ease-in-out infinite;
        }
        .typing-dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-dot:nth-child(3) { animation-delay: 0.4s; }
        @keyframes typingBounce {
            0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
            30% { transform: translateY(-6px); opacity: 1; }
        }

        /* ── Chat Input ──────────────────────────────────────────────── */
        .chat-input-wrapper {
            padding: 0.75rem 1.5rem 1.25rem;
            background: linear-gradient(to top, var(--bg-deep) 50%, transparent);
        }
        .chat-input-box {
            max-width: 780px; margin: 0 auto;
            background: var(--bg-elevated);
            border: 1px solid var(--border-default);
            border-radius: var(--radius-xl);
            display: flex; align-items: flex-end;
            padding: 0.5rem; gap: 0.5rem;
            transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
        }
        .chat-input-box:focus-within {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px var(--accent-glow), var(--shadow-md);
        }
        .chat-input-box textarea {
            flex: 1; border: none; background: transparent;
            color: var(--text-primary); font-family: inherit;
            font-size: 0.9rem; padding: 0.65rem 0.75rem;
            resize: none; outline: none; line-height: 1.5;
            min-height: 24px; max-height: 120px;
        }
        .chat-input-box textarea::placeholder { color: var(--text-muted); }
        .send-btn {
            width: 40px; height: 40px; border-radius: var(--radius-md);
            border: none; cursor: pointer;
            background: linear-gradient(135deg, var(--accent-primary), #4f46e5);
            color: white; display: flex; align-items: center; justify-content: center;
            transition: all var(--transition-fast); flex-shrink: 0;
            box-shadow: 0 2px 8px rgba(99,102,241,0.35);
        }
        .send-btn:hover { filter: brightness(1.15); transform: scale(1.05); }
        .send-btn:active { transform: scale(0.95); }
        .send-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; }
        .send-btn svg { width: 18px; height: 18px; }
        .input-hint {
            text-align: center; margin-top: 0.5rem;
            font-size: 0.7rem; color: var(--text-muted);
        }

        /* ── Tool Panels (Translate, OCR, ASR) ───────────────────────── */
        .tool-panel-scroll {
            flex: 1; overflow-y: auto; padding: 2rem 1.5rem;
        }
        .tool-panel-inner {
            max-width: 620px; margin: 0 auto;
        }
        .tool-hero {
            text-align: center; margin-bottom: 2rem;
            animation: fadeUp 0.5s ease-out;
        }
        .tool-hero-icon {
            width: 56px; height: 56px; margin: 0 auto 1rem;
            border-radius: var(--radius-lg); display: flex;
            align-items: center; justify-content: center;
            font-size: 1.5rem;
        }
        .tool-hero-icon.translate-icon { background: linear-gradient(135deg, #6366f1, #8b5cf6); }
        .tool-hero-icon.ocr-icon { background: linear-gradient(135deg, #06b6d4, #0891b2); }
        .tool-hero-icon.asr-icon { background: linear-gradient(135deg, #f59e0b, #d97706); }
        .tool-hero h2 {
            font-size: 1.3rem; font-weight: 700; letter-spacing: -0.02em;
            margin-bottom: 0.35rem;
        }
        .tool-hero p { font-size: 0.85rem; color: var(--text-secondary); }

        .tool-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-2xl);
            padding: 1.75rem;
            backdrop-filter: blur(16px);
            box-shadow: var(--shadow-lg);
            animation: fadeUp 0.5s ease-out 0.1s both;
        }
        .field-group { margin-bottom: 1.25rem; }
        .field-label {
            display: block; font-size: 0.78rem; font-weight: 600;
            color: var(--text-secondary); margin-bottom: 0.4rem;
            text-transform: uppercase; letter-spacing: 0.06em;
        }
        .field-input, .field-select, .field-textarea {
            width: 100%; padding: 0.8rem 1rem;
            background: var(--bg-input); border: 1px solid var(--border-default);
            border-radius: var(--radius-md); color: var(--text-primary);
            font-family: inherit; font-size: 0.9rem; outline: none;
            transition: all var(--transition-fast);
        }
        .field-input:focus, .field-select:focus, .field-textarea:focus {
            border-color: var(--accent-primary);
            box-shadow: 0 0 0 3px var(--accent-glow);
        }
        .field-textarea { resize: vertical; min-height: 100px; line-height: 1.6; }
        .field-select { cursor: pointer; }

        /* Swap Button */
        .swap-row {
            display: flex; align-items: center; justify-content: center; margin: 0.75rem 0;
        }
        .swap-btn-small {
            width: 36px; height: 36px; border-radius: 50%;
            border: 1px solid var(--border-default);
            background: var(--bg-elevated); color: var(--text-secondary);
            cursor: pointer; display: flex; align-items: center; justify-content: center;
            transition: all var(--transition-fast); font-size: 1rem;
        }
        .swap-btn-small:hover {
            border-color: var(--accent-primary); color: var(--accent-primary-light);
            background: rgba(99,102,241,0.1); transform: rotate(180deg);
        }

        /* Action button */
        .action-btn {
            width: 100%; padding: 0.85rem; border: none;
            border-radius: var(--radius-md); font-size: 0.9rem; font-weight: 600;
            cursor: pointer; color: white;
            display: flex; align-items: center; justify-content: center; gap: 0.5rem;
            transition: all var(--transition-fast);
        }
        .action-btn.primary {
            background: linear-gradient(135deg, var(--accent-primary), #4f46e5);
            box-shadow: 0 4px 16px rgba(99,102,241,0.35);
        }
        .action-btn.secondary {
            background: linear-gradient(135deg, var(--accent-secondary), #0891b2);
            box-shadow: 0 4px 16px rgba(6,182,212,0.3);
        }
        .action-btn.amber {
            background: linear-gradient(135deg, var(--accent-amber), #d97706);
            box-shadow: 0 4px 16px rgba(245,158,11,0.3);
        }
        .action-btn:hover { filter: brightness(1.1); transform: translateY(-1px); }
        .action-btn:active { transform: translateY(0) scale(0.99); }
        .action-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; filter: none; }

        /* Result card */
        .result-card {
            margin-top: 1.25rem; padding: 1.25rem;
            background: rgba(0,0,0,0.25);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-lg);
            display: none; animation: fadeUp 0.3s ease-out;
        }
        .result-card.visible { display: block; }
        .result-label {
            font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.1em; color: var(--text-muted); margin-bottom: 0.5rem;
            display: flex; align-items: center; gap: 0.4rem;
        }
        .result-text {
            font-size: 1rem; color: var(--text-primary);
            line-height: 1.7; white-space: pre-wrap;
            font-weight: 500;
        }
        .result-text.rtl { direction: rtl; text-align: right; font-size: 1.15rem; }
        .result-text.error { color: var(--accent-rose); }
        .result-text.success { color: var(--accent-emerald); }

        /* File Upload Zone */
        .upload-zone {
            border: 2px dashed var(--border-default);
            border-radius: var(--radius-lg); padding: 2rem;
            text-align: center; cursor: pointer;
            transition: all var(--transition-fast);
            background: rgba(255,255,255,0.01);
        }
        .upload-zone:hover {
            border-color: var(--accent-primary);
            background: rgba(99,102,241,0.04);
        }
        .upload-zone.has-file {
            border-color: var(--accent-emerald);
            background: rgba(16,185,129,0.04);
        }
        .upload-zone input[type="file"] { display: none; }
        .upload-icon { font-size: 2rem; margin-bottom: 0.5rem; opacity: 0.6; }
        .upload-text { font-size: 0.85rem; color: var(--text-secondary); }
        .upload-text strong { color: var(--accent-primary-light); }
        .upload-filename {
            margin-top: 0.5rem; font-size: 0.8rem; color: var(--accent-emerald);
            font-weight: 600;
        }

        /* ── Loader ──────────────────────────────────────────────────── */
        .spinner {
            width: 18px; height: 18px; border: 2px solid rgba(255,255,255,0.2);
            border-top-color: white; border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        /* ── Responsive ──────────────────────────────────────────────── */
        @media (max-width: 768px) {
            .sidebar { display: none; }
            .top-bar { padding: 0 1rem; }
            .chat-input-wrapper { padding: 0.5rem 1rem 1rem; }
        }
    </style>
</head>
<body>
    <div class="bg-mesh">
        <div class="orb orb-1"></div>
        <div class="orb orb-2"></div>
        <div class="orb orb-3"></div>
    </div>
    <div class="bg-grid"></div>

    <div class="app-wrapper">
        <!-- ═══ SIDEBAR ═══ -->
        <aside class="sidebar">
            <div class="sidebar-header">
                <div class="logo-row">
                    <div class="logo-icon">&#x1F30D;</div>
                    <div class="logo-text">
                        <h1>Balochi AI</h1>
                        <span>Multi-Agent System</span>
                    </div>
                </div>
            </div>

            <nav class="sidebar-nav">
                <div class="nav-label">Workspace</div>
                <div class="nav-item active" onclick="switchPanel('chat')" id="nav-chat">
                    <div class="nav-icon">&#x1F4AC;</div>
                    <span class="nav-item-text">Agent Chat</span>
                </div>

                <div class="nav-label">Direct Tools</div>
                <div class="nav-item" onclick="switchPanel('translate')" id="nav-translate">
                    <div class="nav-icon">&#x1F310;</div>
                    <span class="nav-item-text">Translation</span>
                </div>
                <div class="nav-item" onclick="switchPanel('ocr')" id="nav-ocr">
                    <div class="nav-icon">&#x1F4F7;</div>
                    <span class="nav-item-text">OCR — Image to Text</span>
                </div>
                <div class="nav-item" onclick="switchPanel('asr')" id="nav-asr">
                    <div class="nav-icon">&#x1F3A4;</div>
                    <span class="nav-item-text">ASR — Speech to Text</span>
                </div>
            </nav>

            <div class="agent-status-panel">
                <div class="status-header">System Status</div>
                <div class="status-item">
                    <div class="status-item-name">
                        <span class="status-dot online"></span> Orchestrator
                    </div>
                    <span class="status-badge ready">Ready</span>
                </div>
                <div class="status-item">
                    <div class="status-item-name">
                        <span class="status-dot online"></span> Translation
                    </div>
                    <span class="status-badge ready">Ready</span>
                </div>
                <div class="status-item">
                    <div class="status-item-name">
                        <span class="status-dot offline"></span> OCR
                    </div>
                    <span class="status-badge limited">Limited</span>
                </div>
                <div class="status-item">
                    <div class="status-item-name">
                        <span class="status-dot offline"></span> ASR
                    </div>
                    <span class="status-badge limited">Limited</span>
                </div>
            </div>
        </aside>

        <!-- ═══ MAIN CONTENT ═══ -->
        <main class="main-content">
            <div class="top-bar">
                <div class="top-bar-title" id="topBarTitle">
                    &#x1F9E0; Agent Chat
                </div>
                <div class="model-badge">
                    <span class="dot"></span> gemini-2.5-flash &middot; ADK 2.0
                </div>
            </div>

            <!-- ═══ CHAT PANEL ═══ -->
            <div class="panel active" id="panel-chat">
                <div class="chat-area" id="chatArea">
                    <div class="chat-container" id="chatContainer">
                        <div class="welcome-hero" id="welcomeHero">
                            <div class="hero-icon">&#x1F30D;</div>
                            <h2>Balochi AI Agent</h2>
                            <p>Ask me anything about Balochi language — translate text, extract text from images, or transcribe speech.</p>
                            <div class="quick-actions">
                                <div class="quick-action" onclick="quickSend('Translate hello to Balochi')">&#x1F310; Translate to Balochi</div>
                                <div class="quick-action" onclick="quickSend('What can you do?')">&#x2728; What can you do?</div>
                                <div class="quick-action" onclick="quickSend('Translate &quot;good morning&quot; to Balochi')">&#x1F305; Good morning in Balochi</div>
                            </div>
                        </div>
                    </div>
                </div>
                <div class="chat-input-wrapper">
                    <div class="chat-input-box">
                        <textarea id="chatInput" placeholder="Message the Balochi AI Agent..." rows="1" onkeydown="handleChatKey(event)" oninput="autoResize(this)"></textarea>
                        <button class="send-btn" onclick="sendToAgent()" id="sendBtn" title="Send message">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                                <line x1="22" y1="2" x2="11" y2="13"></line>
                                <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                            </svg>
                        </button>
                    </div>
                    <div class="input-hint">Balochi AI routes your request to the right sub-agent automatically</div>
                </div>
            </div>

            <!-- ═══ TRANSLATE PANEL ═══ -->
            <div class="panel" id="panel-translate">
                <div class="tool-panel-scroll">
                    <div class="tool-panel-inner">
                        <div class="tool-hero">
                            <div class="tool-hero-icon translate-icon">&#x1F310;</div>
                            <h2>Balochi Translation</h2>
                            <p>Translate between English and Balochi using AI</p>
                        </div>
                        <div class="tool-card">
                            <div class="field-group">
                                <label class="field-label">Direction</label>
                                <select id="transDirection" class="field-select" onchange="updateTransLabels()">
                                    <option value="en-to-bal">English &rarr; Balochi</option>
                                    <option value="bal-to-en">Balochi &rarr; English</option>
                                </select>
                            </div>
                            <div class="field-group">
                                <label class="field-label" id="sourceLabel">Source — English</label>
                                <textarea id="transText" class="field-textarea" placeholder="Type or paste text here..."></textarea>
                            </div>
                            <div class="swap-row">
                                <button class="swap-btn-small" onclick="swapDirection()" title="Swap direction">&#x21C5;</button>
                            </div>
                            <button class="action-btn primary" onclick="runTranslation()" id="transBtn">
                                &#x1F310; Translate
                            </button>
                            <div class="result-card" id="transResult">
                                <div class="result-label">&#x2728; Translation Result</div>
                                <div class="result-text" id="transResultText"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- ═══ OCR PANEL ═══ -->
            <div class="panel" id="panel-ocr">
                <div class="tool-panel-scroll">
                    <div class="tool-panel-inner">
                        <div class="tool-hero">
                            <div class="tool-hero-icon ocr-icon">&#x1F4F7;</div>
                            <h2>Balochi OCR</h2>
                            <p>Extract Balochi Nastaliq script text from images</p>
                        </div>
                        <div class="tool-card">
                            <div class="field-group">
                                <label class="field-label">Upload Image</label>
                                <div class="upload-zone" id="ocrUploadZone" onclick="document.getElementById('ocrFile').click()">
                                    <input type="file" id="ocrFile" accept="image/*" onchange="handleFileSelect(this, 'ocrUploadZone')">
                                    <div class="upload-icon">&#x1F5BC;</div>
                                    <div class="upload-text">Click to upload or drag & drop<br><strong>PNG, JPG, JPEG, WebP</strong></div>
                                    <div class="upload-filename" id="ocrFileName"></div>
                                </div>
                            </div>
                            <button class="action-btn secondary" onclick="runOCR()" id="ocrBtn">
                                &#x1F50D; Extract Text
                            </button>
                            <div class="result-card" id="ocrResult">
                                <div class="result-label">&#x1F4C4; Extracted Text</div>
                                <div class="result-text rtl" id="ocrResultText"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- ═══ ASR PANEL ═══ -->
            <div class="panel" id="panel-asr">
                <div class="tool-panel-scroll">
                    <div class="tool-panel-inner">
                        <div class="tool-hero">
                            <div class="tool-hero-icon asr-icon">&#x1F3A4;</div>
                            <h2>Balochi Speech Recognition</h2>
                            <p>Transcribe Balochi speech audio to text</p>
                        </div>
                        <div class="tool-card">
                            <div class="field-group">
                                <label class="field-label">Upload Audio</label>
                                <div class="upload-zone" id="asrUploadZone" onclick="document.getElementById('asrFile').click()">
                                    <input type="file" id="asrFile" accept="audio/*" onchange="handleFileSelect(this, 'asrUploadZone')">
                                    <div class="upload-icon">&#x1F3B5;</div>
                                    <div class="upload-text">Click to upload or drag & drop<br><strong>WAV, MP3, FLAC, OGG</strong></div>
                                    <div class="upload-filename" id="asrFileName"></div>
                                </div>
                            </div>
                            <button class="action-btn amber" onclick="runASR()" id="asrBtn">
                                &#x1F3A7; Transcribe Audio
                            </button>
                            <div class="result-card" id="asrResult">
                                <div class="result-label">&#x1F4DD; Transcription</div>
                                <div class="result-text rtl" id="asrResultText"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </main>
    </div>

    <script>
    /* ═══════════════════════════════════════════════════════════════
       APPLICATION LOGIC
       ═══════════════════════════════════════════════════════════════ */

    const panelTitles = {
        chat: '&#x1F9E0; Agent Chat',
        translate: '&#x1F310; Translation',
        ocr: '&#x1F4F7; OCR — Image to Text',
        asr: '&#x1F3A4; ASR — Speech to Text'
    };

    function switchPanel(id) {
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
        document.getElementById('panel-' + id).classList.add('active');
        document.getElementById('nav-' + id).classList.add('active');
        document.getElementById('topBarTitle').innerHTML = panelTitles[id];
    }

    // ── Chat Logic ──────────────────────────────────────────────
    function autoResize(el) {
        el.style.height = 'auto';
        el.style.height = Math.min(el.scrollHeight, 120) + 'px';
    }

    function handleChatKey(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendToAgent();
        }
    }

    function quickSend(text) {
        document.getElementById('chatInput').value = text;
        sendToAgent();
    }

    function addAgentMessage(text) {
        const hero = document.getElementById('welcomeHero');
        if (hero) hero.style.display = 'none';
        const container = document.getElementById('chatContainer');
        const group = document.createElement('div');
        group.className = 'msg-group agent';
        group.innerHTML = `
            <div class="msg-avatar agent-avatar">&#x1F916;</div>
            <div class="msg-body">
                <div class="msg-sender">Balochi AI</div>
                <div class="msg-bubble">${escapeHtml(text)}</div>
            </div>`;
        container.appendChild(group);
        scrollChat();
    }

    function addUserMessage(text) {
        const hero = document.getElementById('welcomeHero');
        if (hero) hero.style.display = 'none';
        const container = document.getElementById('chatContainer');
        const group = document.createElement('div');
        group.className = 'msg-group user';
        group.innerHTML = `
            <div class="msg-avatar user-avatar">&#x1F464;</div>
            <div class="msg-body">
                <div class="msg-sender">You</div>
                <div class="msg-bubble">${escapeHtml(text)}</div>
            </div>`;
        container.appendChild(group);
        scrollChat();
    }

    function addStepMessage(text) {
        const container = document.getElementById('chatContainer');
        const step = document.createElement('div');
        step.className = 'msg-step';
        step.innerHTML = `<span class="step-icon">&#x2699;</span> ${escapeHtml(text)}`;
        container.appendChild(step);
        scrollChat();
    }

    function addTypingIndicator() {
        const container = document.getElementById('chatContainer');
        const group = document.createElement('div');
        group.className = 'msg-group agent';
        group.id = 'typingIndicator';
        group.innerHTML = `
            <div class="msg-avatar agent-avatar">&#x1F916;</div>
            <div class="msg-body">
                <div class="msg-sender">Balochi AI</div>
                <div class="msg-bubble">
                    <div class="typing-indicator">
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                    </div>
                </div>
            </div>`;
        container.appendChild(group);
        scrollChat();
    }

    function removeTypingIndicator() {
        const el = document.getElementById('typingIndicator');
        if (el) el.remove();
    }

    function scrollChat() {
        const area = document.getElementById('chatArea');
        requestAnimationFrame(() => { area.scrollTop = area.scrollHeight; });
    }

    function escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    async function sendToAgent() {
        const input = document.getElementById('chatInput');
        const btn = document.getElementById('sendBtn');
        const query = input.value.trim();
        if (!query) return;

        addUserMessage(query);
        input.value = '';
        input.style.height = 'auto';
        btn.disabled = true;
        addTypingIndicator();

        try {
            const response = await fetch('/api/agent', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ query })
            });
            const data = await response.json();
            removeTypingIndicator();

            if (data.events && data.events.length > 0) {
                data.events.forEach(ev => {
                    if (ev.type === 'step') addStepMessage(ev.text);
                    else if (ev.type === 'response') addAgentMessage(ev.text);
                });
            } else {
                addAgentMessage("I couldn't generate a response. Please try again.");
            }
        } catch (err) {
            removeTypingIndicator();
            addAgentMessage("Connection error: " + err.message);
        } finally {
            btn.disabled = false;
        }
    }

    // ── Translation Logic ───────────────────────────────────────
    function updateTransLabels() {
        const dir = document.getElementById('transDirection').value;
        document.getElementById('sourceLabel').textContent =
            dir === 'en-to-bal' ? 'Source — English' : 'Source — Balochi';
    }

    function swapDirection() {
        const sel = document.getElementById('transDirection');
        sel.value = sel.value === 'en-to-bal' ? 'bal-to-en' : 'en-to-bal';
        updateTransLabels();
    }

    async function runTranslation() {
        const text = document.getElementById('transText').value;
        const direction = document.getElementById('transDirection').value;
        const resultCard = document.getElementById('transResult');
        const resultText = document.getElementById('transResultText');
        const btn = document.getElementById('transBtn');

        if (!text.trim()) return alert("Please enter text to translate.");
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Translating...';
        resultCard.classList.remove('visible');

        try {
            const resp = await fetch('/api/translate', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ text, direction })
            });
            const data = await resp.json();
            resultCard.classList.add('visible');
            if (data.status === 'success') {
                resultText.className = direction === 'en-to-bal' ? 'result-text rtl' : 'result-text';
                resultText.textContent = data.translated_text;
            } else {
                resultText.className = 'result-text error';
                resultText.textContent = data.message;
            }
        } catch (err) {
            resultCard.classList.add('visible');
            resultText.className = 'result-text error';
            resultText.textContent = 'Network error: ' + err.message;
        } finally {
            btn.disabled = false;
            btn.innerHTML = '&#x1F310; Translate';
        }
    }

    // ── File Upload Logic ───────────────────────────────────────
    function handleFileSelect(input, zoneId) {
        const zone = document.getElementById(zoneId);
        const nameEl = zone.querySelector('.upload-filename');
        if (input.files.length > 0) {
            zone.classList.add('has-file');
            nameEl.textContent = '\\u2705 ' + input.files[0].name;
        } else {
            zone.classList.remove('has-file');
            nameEl.textContent = '';
        }
    }

    async function runOCR() {
        const fileInput = document.getElementById('ocrFile');
        const resultCard = document.getElementById('ocrResult');
        const resultText = document.getElementById('ocrResultText');
        const btn = document.getElementById('ocrBtn');

        if (fileInput.files.length === 0) return alert("Please select an image file.");
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Processing...';
        resultCard.classList.remove('visible');

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        try {
            const resp = await fetch('/api/ocr', { method: 'POST', body: formData });
            const data = await resp.json();
            resultCard.classList.add('visible');
            if (data.status === 'success') {
                resultText.className = 'result-text rtl';
                resultText.textContent = data.extracted_text;
            } else {
                resultText.className = 'result-text error';
                resultText.textContent = data.message;
            }
        } catch (err) {
            resultCard.classList.add('visible');
            resultText.className = 'result-text error';
            resultText.textContent = 'Network error: ' + err.message;
        } finally {
            btn.disabled = false;
            btn.innerHTML = '&#x1F50D; Extract Text';
        }
    }

    async function runASR() {
        const fileInput = document.getElementById('asrFile');
        const resultCard = document.getElementById('asrResult');
        const resultText = document.getElementById('asrResultText');
        const btn = document.getElementById('asrBtn');

        if (fileInput.files.length === 0) return alert("Please select an audio file.");
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Transcribing...';
        resultCard.classList.remove('visible');

        const formData = new FormData();
        formData.append('file', fileInput.files[0]);

        try {
            const resp = await fetch('/api/asr', { method: 'POST', body: formData });
            const data = await resp.json();
            resultCard.classList.add('visible');
            if (data.status === 'success') {
                resultText.className = 'result-text rtl';
                resultText.textContent = data.transcribed_text;
            } else {
                resultText.className = 'result-text error';
                resultText.textContent = data.message;
            }
        } catch (err) {
            resultCard.classList.add('visible');
            resultText.className = 'result-text error';
            resultText.textContent = 'Network error: ' + err.message;
        } finally {
            btn.disabled = false;
            btn.innerHTML = '&#x1F3A7; Transcribe Audio';
        }
    }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTML_CONTENT

@app.post("/api/translate")
async def api_translate(req: TranslateRequest):
    res = translate_balochi(req.text, req.direction)
    return res

@app.post("/api/ocr")
async def api_ocr(file: UploadFile = File(...)):
    # Save uploaded file to a temp location
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        shutil.copyfileobj(file.file, temp)
        temp_path = temp.name

    try:
        # Run OCR
        res = extract_balochi_text(temp_path)
        return res
    finally:
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/asr")
async def api_asr(file: UploadFile = File(...)):
    # Save uploaded file to a temp location
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        shutil.copyfileobj(file.file, temp)
        temp_path = temp.name

    try:
        # Run ASR
        res = transcribe_balochi_speech(temp_path)
        return res
    finally:
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/agent")
async def api_agent(req: AgentRequest):
    session = await get_or_create_session(req.user_id)
    
    content = types.Content(
        role="user",
        parts=[types.Part(text=req.query)],
    )

    events_list = []
    
    try:
        async for event in runner.run_async(
            user_id=req.user_id,
            session_id=session.id,
            new_message=content,
        ):
            # Capture step info and trace logic
            if event.node_name:
                step_text = f"⚙️ Running Node: {event.node_name}"
                if step_text not in [e.get('text') for e in events_list]:
                    events_list.append({"type": "step", "text": step_text})

            # Check if there is output text
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        events_list.append({"type": "response", "text": part.text})
                        
    except Exception as exc:
        events_list.append({"type": "response", "text": f"❌ Error: {str(exc)}"})

    return {"events": events_list}

def start_server(port: int = 8000):
    uvicorn.run(app, host="127.0.0.1", port=port)

if __name__ == "__main__":
    start_server()
