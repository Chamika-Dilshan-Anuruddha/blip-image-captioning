""" Device detection: CUDA > MPS (Apple Silicon) > CPU"""

from __future__ import annotations

import torch
from image_captioning.utils.logger import get_logger

logger = get_logger(__name__)

def get_device(preferred: str | None = None) -> torch.device:

    if preferred:
        preferred = preferred.lower().strip()
        if preferred == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available on this machine")
        if preferred == "mps" and not(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS requested but not available on this machine.")
        device = torch.device(preferred)
        logger.info("Using forced device: %s",device)
        return device
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info("CUDA detected - using GPU: %s", torch.cuda.get_device_name(0))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Apple MPS detected - using Apple Silicon GPU")
    else:
        device = torch.device("cpu")
        logger.info("No GPU found - using CPU")
        
    return device
