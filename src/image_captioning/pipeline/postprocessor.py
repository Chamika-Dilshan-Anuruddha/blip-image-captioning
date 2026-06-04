""" Post-processing utilities for raw model-generated captions."""

from __future__ import annotations

import re

from image_captioning.utils import get_logger

logger = get_logger(__name__)

_BLIP_PREFIX_RE = re.compile(r"^\s*(a\s+photo\s+of\s+)", re.IGNORECASE) # Matches captions beginning with: a photo of, A photo of,...

_WHITESPACE_RE = re.compile(r"\s{2,}") # Matches two or more whitespace characters.
_TRAILING_PUNCT_RE = re.compile(r"[,;:]\s*$") # Matches punctuation at the end: dog running, dog running;

class PostProcessor:

    def __init__(self, strip_blip_prefix: bool = False, ensure_period: bool = True, capitalise: bool = True):

        self.strip_blip_prefix = strip_blip_prefix
        self.ensure_period = ensure_period
        self.capitalise = capitalise

    def clean(self, raw: str) -> str:

        caption = raw.strip()
        # This replaces multiple spaces with nothing.
        caption = _WHITESPACE_RE.sub(" ",caption).strip() 

        #  Remove "a photo of a dog" like things
        if self.strip_blip_prefix:
            caption = _BLIP_PREFIX_RE.sub("", caption).strip()
        
        # Remove trailing punctuations of , ; :
        caption = _TRAILING_PUNCT_RE.sub("",caption).strip()

        # Capitalize first letter
        if self.capitalise and caption:
            caption = caption[0].upper() + caption[1:]

        # Add fullstop to the end of the caption
        if self.ensure_period and caption and caption[-1] not in {".", "!", "?"}:
            caption += "."

        logger.debug("Post-processed: %r -> %r", raw, caption)
        return caption
    
    def format_for_display(self, caption: str, max_width: int = 80) -> str:
        import textwrap
        return textwrap.fill(caption, width=max_width)
        