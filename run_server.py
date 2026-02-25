"""Run the FastAPI server.

Usage::

    python run_server.py
"""

import uvicorn

from app.config import HOST, PORT

if __name__ == "__main__":
    uvicorn.run(
        "app.server:app",
        host=HOST,
        port=PORT,
        reload=True,
        log_level="info",
    )
