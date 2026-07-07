"""
Entry point for running the Balochi AI agent directly:

    python -m app

This is an alternative to `agents-cli run app` or `adk run app`.
Useful for local debugging without the CLI installed.
"""

import os
import sys

from dotenv import load_dotenv


def main():
    """Boot the Balochi AI orchestrator agent."""
    # Load .env file (if present) so HF_TOKEN and GOOGLE_API_KEY are available
    load_dotenv()

    # Verify critical environment variables early
    missing = []
    if not os.environ.get("GOOGLE_API_KEY"):
        missing.append("GOOGLE_API_KEY")
    if not os.environ.get("HF_TOKEN"):
        missing.append("HF_TOKEN")

    if missing:
        print(
            f"ERROR: Missing required environment variables: {', '.join(missing)}\n"
            f"Copy .env.example to .env and fill in the values.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Import here (after env is loaded) so agent construction can read env vars
    from app.agent import root_agent  # noqa: F811

    print(f"Balochi AI Agent ready.")
    print(f"  Orchestrator : {root_agent.name}")
    print(f"  Sub-agents   : {[a.name for a in root_agent.sub_agents]}")
    print(f"  Model        : {root_agent.model}")
    print()
    print("Use `agents-cli run app` or `adk run app` to start interactively.")
    print("Use `agents-cli eval evals/` to run evaluation test cases.")


if __name__ == "__main__":
    main()
