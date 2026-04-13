"""ollocr -- OCR powered by Ollama vision models."""

from ollocr.client import (
    ask,
    image_to_string,
    image_to_data,
    Reader,
    configure,
)

__all__ = [
    "ask",
    "image_to_string",
    "image_to_data",
    "Reader",
    "configure",
]
