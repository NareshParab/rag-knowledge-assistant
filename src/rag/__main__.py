"""Start the app:  uv run python -m rag   (or the `rag-serve` command).

By default it listens on this computer only. Listening on any other address without an access
token is refused, because anyone who could reach the port could read, change or delete everything.
"""

from __future__ import annotations

import argparse
import sys

from rag.config import Settings

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def check_exposure(host: str, settings: Settings, allow_open: bool = False) -> str | None:
    """Return a reason to refuse starting, or None if it is safe to proceed."""
    if host in LOCAL_HOSTS or allow_open:
        return None
    if not settings.api_token.get_secret_value():
        return (
            f"Refusing to listen on {host} without an access token. Set RAG_API_TOKEN, "
            "or use 127.0.0.1 to keep the app on this computer."
        )
    return None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="restart on code changes (development)")
    ap.add_argument(
        "--allow-open", action="store_true", help="listen on a public address without a token"
    )
    args = ap.parse_args(argv)

    problem = check_exposure(args.host, Settings(), args.allow_open)
    if problem:
        sys.stderr.write(problem + "\n")
        raise SystemExit(2)

    import uvicorn

    uvicorn.run(
        "rag.api.app:create_app", factory=True, host=args.host, port=args.port, reload=args.reload
    )


if __name__ == "__main__":
    main()
