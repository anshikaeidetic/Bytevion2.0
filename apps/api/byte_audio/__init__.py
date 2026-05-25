"""Byte's proprietary audio pipeline.

All ASR / vision / Q&A calls route through the user's wired
`ByteModelConnection` entries. Local compute is signal-processing only —
no bundled ML models on the server (the legacy local Whisper path is
retired by `BYTE_MEDIA_PIPELINE_ENABLED` gating in attachments.py).
"""

from __future__ import annotations
