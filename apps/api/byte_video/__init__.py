"""Byte's proprietary video pipeline.

All vision / Q&A / embedding calls route through the user's wired
`ByteModelConnection` entries. Local compute is signal-processing only —
no bundled ML models on the server. Existing `rapidocr-onnxruntime` is
reused for OCR (already shipped, tiny CV OCR, not an LLM).
"""

from __future__ import annotations
