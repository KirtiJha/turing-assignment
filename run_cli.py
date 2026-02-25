"""CLI entry point.

Usage::

    python run_cli.py              # local mode
    python run_cli.py --api        # connect to FastAPI server
"""

from app.cli import main

if __name__ == "__main__":
    main()
