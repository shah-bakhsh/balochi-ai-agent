# balochi-ai-agent app package
#
# ADK 2.0 / agents-cli entry point.
# The `root_agent` must be importable from this package for:
#   - `agents-cli run app`
#   - `adk run app`

from app.agent import root_agent

__all__ = ["root_agent"]
