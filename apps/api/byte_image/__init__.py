"""Byte's proprietary image pipeline.

All vision Q&A routes through the user's wired `ByteModelConnection`
entries (existing native LLMs). Local compute is signal-processing only —
no bundled neural models on the server. Existing `rapidocr-onnxruntime`
is reused for OCR (already shipped, tiny CV OCR, not an LLM).
"""

from __future__ import annotations
