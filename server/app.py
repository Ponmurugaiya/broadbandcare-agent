"""
FastAPI application for the BroadbandCare Environment.

Reads BROADBANDCARE_TASK env var to select which task to serve.
Valid tasks: change_mobile_number, recharge_not_working, no_internet_angry

Endpoints:
    POST /reset   — Reset environment, returns initial observation
    POST /step    — Execute an action, returns observation + reward
    GET  /state   — Current episode state
    GET  /schema  — Action/observation schemas
    WS   /ws      — WebSocket endpoint for persistent sessions
    GET  /health  — Container health check
    GET  /web     — Built-in interactive web UI

Usage (development):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

Usage (production):
    uvicorn server.app:app --host 0.0.0.0 --port 8000

Or via uv:
    uv run server
"""

import os

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError(
        "openenv-core is required. Install with: pip install openenv-core"
    ) from e

try:
    from ..models import BroadbandcareAction, BroadbandcareObservation
    from .broadbandcare_environment import BroadbandcareEnvironment
except ImportError:
    import sys as _sys
    _here = os.path.dirname(os.path.abspath(__file__))          # .../server/
    _root = os.path.dirname(_here)                              # .../broadbandcare/
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from models import BroadbandcareAction, BroadbandcareObservation  # noqa
    from server.broadbandcare_environment import BroadbandcareEnvironment  # noqa


# Create a single shared instance for HTTP mode (so state persists across requests)
# In a WebSocket or production MCP scenario, a factory can be used per-session.
_global_env = BroadbandcareEnvironment()

app = create_app(
    lambda: _global_env,
    BroadbandcareAction,
    BroadbandcareObservation,
    env_name="broadbandcare",
    max_concurrent_envs=1,
)


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for direct execution.

    Examples:
        uv run server
        python -m broadbandcare.server.app
    """
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="BroadbandCare Environment Server")
    parser.add_argument("--host", default=host)
    parser.add_argument("--port", type=int, default=port)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

