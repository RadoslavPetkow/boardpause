"""Board transcription with the local VLM (wraps llm.py)."""

from __future__ import annotations

import time

import llm

PROMPT = (
    "This is a photo of a classroom whiteboard. Transcribe everything written on it as Markdown, "
    "preserving line breaks, formulas and list numbering exactly as written. "
    "Output only the transcription, no commentary. If the board is empty, output: (empty)"
)


def transcribe(png_bytes: bytes, model: str = "qwen3-vl:4b-instruct") -> tuple[str, float]:
    """Returns (markdown text, wall seconds)."""
    t0 = time.perf_counter()
    text = llm.ask(png_bytes, PROMPT, model, max_side=1024, options={"temperature": 0, "num_predict": 512})
    return text, time.perf_counter() - t0


def warm(model: str = "qwen3-vl:4b-instruct") -> None:
    llm.warm_up(model)
