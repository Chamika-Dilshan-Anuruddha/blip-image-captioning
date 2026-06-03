""" Abstract base class for all the captioner implementations"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from PIL import Image
from image_captioning.utils.logger import get_logger

logger = get_logger(__name__)

class BaseCaptioner(ABC):

    def __init__(self, device: str | None ) -> None:
        # Avoid unnecessary imports until actually needed.
        # This is called a lazy import.
        from image_captioning.utils.device import get_device

        self._device = get_device(device)
        self._model_loaded : bool = False
        logger.info("%s initialised on device '%s'", self.__class__.__name__, self._device)

    # ________________Abstract interface________________
    @abstractmethod
    def load_model(self) -> None:
        """ Download.load model weights into memory."""

    @abstractmethod
    def generate_caption(self,image:Image.Image) -> str:
        """ Generate a text caption for image."""


    # ________________Convenience helpers________________
    def caption_from_path(self,path: str | Path) -> str:
        image = self._load_image(path)
        return self.generate_caption(image)
    
    def caption_batch(self,images: list[Image.Image]) -> list[str]:
        return [self.generate_caption(img) for img in images]
    

    # ________________internal helpers________________
    def _ensure_loaded(self) -> None:
        # Lazy-lading: the model loads only when first needed.
        if not self._model_loaded:
            logger.info("Lazy-lading model for %s ...", self.__class__.__name__)
            self.load_model()

    @staticmethod
    def _load_image(path: str | Path) -> Image.Image:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path).convert("RGB")
    
    @property
    def device(self):
        return self._device
    
    def __repr__(self) -> str:
        # Controls object representation.
        return f"{self.__class__.__name__}(device={self._device})"