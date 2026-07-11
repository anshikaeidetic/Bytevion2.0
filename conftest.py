import asyncio
import sys
import warnings

# Windows test shim: the default Proactor event loop deadlocks the TestClient plus
# in-process socketserver integration tests on Windows. Forcing the Selector loop
# matches the Linux CI behavior so the full suite runs locally on Windows too. This
# is guarded to Windows only, so Linux and CI keep their default loop unchanged.
if sys.platform.startswith("win"):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass
