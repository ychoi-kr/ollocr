"""Core OCR client wrapping Ollama's OpenAI-compatible vision API."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_config: dict[str, Any] = {}


def _load_config() -> dict[str, Any]:
    """Load config from .env (searched upward) and environment variables."""
    if not _config:
        load_dotenv()  # loads .env from cwd or parents
        _config["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        _config["model"] = os.getenv("OLLAMA_MODEL", "gemma4:26b")
    return _config


def configure(*, base_url: str | None = None, model: str | None = None) -> None:
    """Override configuration at runtime.

    >>> import ollocr
    >>> ollocr.configure(base_url="http://192.168.0.10:11434", model="gemma4:26b")
    """
    cfg = _load_config()
    if base_url is not None:
        cfg["base_url"] = base_url
    if model is not None:
        cfg["model"] = model


def _get_client() -> OpenAI:
    cfg = _load_config()
    return OpenAI(base_url=f"{cfg['base_url']}/v1", api_key="ollama")


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

ImageLike = Union[str, Path, bytes, "Image.Image", "numpy.ndarray"]


def _to_base64(image: ImageLike) -> tuple[str, str]:
    """Convert various image types to (base64_str, mime_type)."""
    # file path
    if isinstance(image, (str, Path)):
        path = Path(image)
        suffix = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
            ".tiff": "image/tiff",
            ".tif": "image/tiff",
        }.get(suffix, "image/png")
        return base64.b64encode(path.read_bytes()).decode(), mime

    # raw bytes
    if isinstance(image, bytes):
        return base64.b64encode(image).decode(), "image/png"

    # PIL Image
    if isinstance(image, Image.Image):
        buf = io.BytesIO()
        fmt = image.format or "PNG"
        image.save(buf, format=fmt)
        mime = f"image/{fmt.lower()}"
        return base64.b64encode(buf.getvalue()).decode(), mime

    # numpy array -> PIL -> base64
    try:
        import numpy as np
        if isinstance(image, np.ndarray):
            pil = Image.fromarray(image)
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode(), "image/png"
    except ImportError:
        pass

    raise TypeError(f"Unsupported image type: {type(image)}")


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_PROMPT_EXTRACT = (
    "Extract all text from this image exactly as it appears. "
    "Return only the extracted text, no explanations."
)

_PROMPT_EXTRACT_LANG = (
    "Extract all text from this image exactly as it appears. "
    "The text is in {lang}. Return only the extracted text, no explanations."
)

_PROMPT_DATA = (
    "Extract all text from this image with positional information. "
    "Return a JSON array where each element has: "
    '"text" (the recognized string), '
    '"confidence" (0.0-1.0 estimate). '
    "Return only valid JSON, no explanations."
)

_PROMPT_READTEXT = (
    "Extract all text regions from this image. "
    "Return a JSON array where each element has: "
    '"bbox" (four [x,y] corner points as [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]), '
    '"text" (the recognized string), '
    '"confidence" (0.0-1.0 estimate). '
    "Return only valid JSON, no explanations."
)

# ---------------------------------------------------------------------------
# API call
# ---------------------------------------------------------------------------


def _strip_think(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks from model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _ask_vision(image: ImageLike, prompt: str, max_tokens: int = 4096) -> str:
    """Send an image + prompt to the Ollama vision model."""
    b64, mime = _to_base64(image)
    client = _get_client()
    cfg = _load_config()

    resp = client.chat.completions.create(
        model=cfg["model"],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                        },
                    },
                ],
            }
        ],
        max_tokens=max_tokens,
    )
    return _strip_think(resp.choices[0].message.content)


# ---------------------------------------------------------------------------
# Generic vision API
# ---------------------------------------------------------------------------


def ask(
    image: ImageLike,
    prompt: str,
    **kwargs: Any,
) -> str:
    """Send a custom prompt with an image to the vision model.

    Parameters
    ----------
    image : str, Path, bytes, PIL.Image, or numpy.ndarray
    prompt : str
        Free-form instruction for the vision model.

    Returns
    -------
    str : model response
    """
    return _ask_vision(image, prompt, **kwargs)


# ---------------------------------------------------------------------------
# pytesseract-style API
# ---------------------------------------------------------------------------


def image_to_string(
    image: ImageLike,
    lang: str | None = None,
    **kwargs: Any,
) -> str:
    """Extract text from an image. Compatible with ``pytesseract.image_to_string``.

    Parameters
    ----------
    image : str, Path, bytes, PIL.Image, or numpy.ndarray
    lang : optional language hint (e.g. "kor", "eng", "kor+eng")

    Returns
    -------
    str : extracted text
    """
    if lang:
        prompt = _PROMPT_EXTRACT_LANG.format(lang=lang)
    else:
        prompt = _PROMPT_EXTRACT
    return _ask_vision(image, prompt, **kwargs)


def image_to_data(
    image: ImageLike,
    lang: str | None = None,
    **kwargs: Any,
) -> list[dict]:
    """Extract text with metadata. Returns a list of dicts with 'text' and 'confidence'.

    Similar in spirit to ``pytesseract.image_to_data`` but returns parsed dicts
    instead of TSV, since bounding boxes from a generative model are approximate.
    """
    raw = _ask_vision(image, _PROMPT_DATA, **kwargs)
    return _parse_json_array(raw)


# ---------------------------------------------------------------------------
# EasyOCR-style API
# ---------------------------------------------------------------------------


class Reader:
    """EasyOCR-compatible reader.

    >>> reader = ollocr.Reader(["ko", "en"])
    >>> results = reader.readtext("page.png")
    """

    def __init__(
        self,
        lang_list: Sequence[str] | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
    ):
        self.lang_list = list(lang_list) if lang_list else []
        if base_url or model:
            configure(base_url=base_url, model=model)

    def readtext(
        self,
        image: ImageLike,
        detail: int = 1,
        paragraph: bool = False,
        **kwargs: Any,
    ) -> list:
        """Read text from an image.

        Parameters
        ----------
        detail : int
            0 = list of strings, 1 = list of (bbox, text, confidence) tuples
        paragraph : bool
            If True, merge lines into paragraphs (detail=0 only).
        """
        if detail == 0:
            text = image_to_string(image, lang=",".join(self.lang_list) or None)
            if paragraph:
                # collapse lines into paragraphs separated by blank lines
                paragraphs = re.split(r"\n{2,}", text.strip())
                return [p.replace("\n", " ") for p in paragraphs]
            return text.strip().splitlines()

        # detail == 1: return (bbox, text, confidence) tuples
        raw = _ask_vision(image, _PROMPT_READTEXT)
        items = _parse_json_array(raw)
        results = []
        for item in items:
            bbox = item.get("bbox", [[0, 0], [0, 0], [0, 0], [0, 0]])
            text = item.get("text", "")
            conf = float(item.get("confidence", 0.0))
            results.append((bbox, text, conf))
        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_json_array(text: str) -> list[dict]:
    """Best-effort extraction of a JSON array from model output."""
    # Try direct parse first
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass
    # Try to find a JSON array in the text
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return [{"text": text, "confidence": 0.0}]
