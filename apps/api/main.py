import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Re-exported as `main:app` so uvicorn / gunicorn can load it by string reference.
from byte_api.app import app as app
