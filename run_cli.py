"""CLI entry point.

Usage::

    python run_cli.py              # local mode (single process)
    python run_cli.py --api        # auto‑starts server + CLI client
    python run_cli.py --api --url http://host:port  # remote server
"""

from app.cli import main

if __name__ == "__main__":
    main()
