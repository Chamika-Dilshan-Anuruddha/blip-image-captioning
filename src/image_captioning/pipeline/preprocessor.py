""" Image loading and preprocessing utilities"""

from __future__  import annotations

from pathlib import Path

from PIL import Image, ImageOps

from image_captioning.config import settings
from image_captioning.utils import get_logger

logger = get_logger(__name__)

class PreProcessor:

    def __init__(self, max_size: int | None = None, min_size: int | None = None) -> None:
        self.max_size = max_size or settings.image_max_size
        self.min_size = min_size or settings.image_min_size
    
    # ___________ Public API _______________________________________________________________

    def prepare(self, source: str | Path | Image.Image) -> Image.Image:
        image = self._load(source)
        image = self._to_rgb(image)
        image = self._resize(image)
        return image
    
    def load_from_path(self, path: str | Path) -> Image.Image:
        return self.prepare(Path(path))
    

    # ___________ Internal Helpers ___________________________________________________________
    
    @staticmethod
    def _load(source: str | Path | Image.Image) -> Image.Image:
        if isinstance(source, Image.Image):
            return source
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        logger.debug("Loading image from: %s",path)
        return Image.open(path)
    

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            logger.debug("Converting image mode %s -> RGB",image.mode)
            image = image.convert("RGB")
        return image
    
    def _resize(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        # downscale if too large
        if max(w,h) > self.max_size:
            image.thumbnail((self.max_size, self.max_size), Image.LANCZOS)
            logger.debug("Downscaled image to %s", image.size)
        
        # pad if too small
        w,h = image.size
        if min(w,h) < self.min_size:
            new_size = ( max(w,self.min_size), max(h,self.min_size))
            padded = Image.new("RGB", new_size, (255,255,255))
            offset = ((new_size[0] -w )//2, (new_size[1] - h)//2)
            padded.paste(image,offset)
            image = padded
            logger.debug("Padded image to %s", image.size)
        
        return image




