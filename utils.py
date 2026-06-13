from __future__ import annotations

import io
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from PIL import Image

LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def image_to_bytes(image: Image.Image | np.ndarray | str | Path) -> bytes:
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image, NumPy array, or image path.")

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def bytes_to_wav(audio_bytes: bytes) -> str:
    if not audio_bytes:
        raise ValueError("Audio data is empty.")

    output = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    output.write(audio_bytes)
    output.close()
    return output.name


def read_audio_bytes(audio_path: str | Path) -> bytes:
    return Path(audio_path).read_bytes()


def safe_call(
    fn: Callable[..., T],
    *args: Any,
    fallback: T | None = None,
    warn: str = "Something went wrong.",
    **kwargs: Any,
) -> T | None:
    try:
        return fn(*args, **kwargs)
    except Exception:
        LOGGER.exception("Third Eye stage failed: %s", getattr(fn, "__name__", fn))
        try:
            import gradio as gr

            gr.Warning(warn)
        except Exception:
            LOGGER.warning(warn)
        return fallback

