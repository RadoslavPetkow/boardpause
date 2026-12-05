"""Thin wrapper around a local Ollama vision model."""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass
from typing import TypeVar

import ollama
from PIL import Image
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "qwen3-vl:4b"
MAX_SIDE = 1024
KEEP_ALIVE = "30m"

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_client = ollama.Client()

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Human-readable error for the UI."""


class InvalidJSONError(LLMError):
    """Model output failed validation twice. .raw holds the last output."""

    def __init__(self, msg: str, raw: str):
        super().__init__(msg)
        self.raw = raw


@dataclass
class CallStats:
    """Filled in by ask/ask_json when passed as stats=. Summed over retries."""

    model: str = ""
    image_px: str = ""  # "WxH" actually sent
    prompt_tokens: int = 0
    output_tokens: int = 0  # includes hidden thinking tokens
    total_s: float = 0.0  # wall clock, incl. downscale + retries
    load_s: float = 0.0
    prefill_s: float = 0.0  # prompt eval (image + text); ~0 means a prompt-cache hit
    attempts: int = 0
    truncated: bool = False  # hit num_predict on the last attempt


def downscale(image_bytes: bytes, max_side: int | None = MAX_SIDE) -> bytes:
    """Shrink so the long side is <= max_side. Returns PNG bytes.
    max_side=None sends the original bytes untouched (full resolution)."""
    if max_side is None:
        return image_bytes
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def strip_think(text: str) -> str:
    text = _THINK_RE.sub("", text)
    # Unclosed opening tag (output cut off mid-thought) or stray closing tag.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _chat(
    messages: list[dict],
    model: str,
    fmt=None,
    think: bool = False,
    options: dict | None = None,
    stats: CallStats | None = None,
) -> str:
    try:
        resp = _client.chat(
            model=model,
            messages=messages,
            think=think,
            keep_alive=KEEP_ALIVE,
            format=fmt,
            options=options,
        )
    except ConnectionError as e:
        raise LLMError(
            "Can't reach Ollama at http://localhost:11434. Start it with `ollama serve` "
            "(or open the Ollama app)."
        ) from e
    except ollama.ResponseError as e:
        if e.status_code == 404 or "not found" in str(e).lower():
            raise LLMError(f"Model '{model}' isn't pulled. Run: ollama pull {model}") from e
        raise LLMError(f"Ollama error: {e}") from e
    if stats is not None:
        stats.model = model
        stats.prompt_tokens += resp.prompt_eval_count or 0
        stats.output_tokens += resp.eval_count or 0
        stats.load_s += (resp.load_duration or 0) / 1e9
        stats.prefill_s += (resp.prompt_eval_duration or 0) / 1e9
        stats.attempts += 1
        stats.truncated = resp.done_reason == "length"
    return strip_think(resp.message.content or "")


def _messages(
    image_bytes: bytes | None, prompt: str, max_side: int | None, stats: CallStats | None
) -> list[dict]:
    msg: dict = {"role": "user", "content": prompt}
    if image_bytes:
        img = downscale(image_bytes, max_side)
        msg["images"] = [img]
        if stats is not None:
            w, h = Image.open(io.BytesIO(img)).size
            stats.image_px = f"{w}x{h}"
    return [msg]


def ask(
    image_bytes: bytes | None,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    max_side: int | None = MAX_SIDE,
    think: bool = False,
    options: dict | None = None,
    stats: CallStats | None = None,
) -> str:
    """Send an (optional) image + prompt, return the text answer."""
    t0 = time.perf_counter()
    try:
        msgs = _messages(image_bytes, prompt, max_side, stats)
        return _chat(msgs, model, think=think, options=options, stats=stats)
    finally:
        if stats is not None:
            stats.total_s = time.perf_counter() - t0


def _extract_json(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def ask_json(
    image_bytes: bytes | None,
    prompt: str,
    pydantic_model: type[T],
    model: str = DEFAULT_MODEL,
    *,
    max_side: int | None = MAX_SIDE,
    think: bool = False,
    options: dict | None = None,
    stats: CallStats | None = None,
) -> T:
    """Ask for JSON matching pydantic_model; validate; retry once on bad output.
    Raises InvalidJSONError (with .raw) if both attempts fail."""
    t0 = time.perf_counter()
    schema = pydantic_model.model_json_schema()
    full_prompt = (
        f"{prompt}\n\nRespond ONLY with JSON matching this schema:\n{json.dumps(schema)}"
    )
    try:
        messages = _messages(image_bytes, full_prompt, max_side, stats)
        last_err: Exception | None = None
        raw = ""
        for _ in range(2):
            local = CallStats()
            raw = _chat(messages, model, fmt=schema, think=think, options=options, stats=local)
            if stats is not None:
                stats.model = model
                stats.prompt_tokens += local.prompt_tokens
                stats.output_tokens += local.output_tokens
                stats.load_s += local.load_s
                stats.prefill_s += local.prefill_s
                stats.attempts += local.attempts
                stats.truncated = local.truncated
            try:
                return pydantic_model.model_validate_json(_extract_json(raw))
            except ValidationError as e:
                last_err = e
                hint = " Your reply was cut off: be much shorter." if local.truncated else ""
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"That was invalid: {e.errors()[:3]}.{hint} "
                        "Reply again with ONLY valid JSON matching the schema.",
                    },
                ]
        raise InvalidJSONError(f"Model returned invalid JSON twice: {last_err}", raw)
    finally:
        if stats is not None:
            stats.total_s = time.perf_counter() - t0


def list_vision_models() -> list[str]:
    """Installed models whose name contains 'vl'. Empty list if Ollama is down."""
    try:
        models = _client.list().models
    except Exception:
        return []
    return sorted(m.model for m in models if m.model and "vl" in m.model.lower())


def warm_up(model: str = DEFAULT_MODEL) -> None:
    """Load the model (incl. vision encoder) into memory with a tiny request."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buf, format="PNG")
    _chat(
        [{"role": "user", "content": "Hi", "images": [buf.getvalue()]}],
        model,
        options={"num_predict": 1},
    )
