""" BLIP (Bootstrapping Languate - Image Pre-training) captioner."""

from __future__ import annotations

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor
# BlipProcessor --> Converts images into tensors ,  BlipForConditionalGeneration --> the model Generates captions.
from image_captioning.config.settings import settings
from image_captioning.model.base_captioner import BaseCaptioner
from image_captioning.pipeline import Postprocessor
from image_captioning.pipeline import Preprocessor
from image_captioning.utils.logger import get_logger

logger = get_logger(__name__)

class BLIPCaptioner(BaseCaptioner):

    def __init__(self,model_id: str | None = None,device: str | None = None):

        super().__init__(device=device)
        self.model_id = model_id or settings.blip_model_id
        self._processor : BlipProcessor | None = None
        self._model : BlipForConditionalGeneration | None = None
        self._preprocessor = Preprocessor()
        self._postprocessor = Postprocessor()

    
    def load_model(self):

        logger.info("Loading BLIP model: %s", self.model_id)
        self._processor = BlipProcessor.from_pretrained(self.model_id)
        self._model = BlipForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self._device.type == "cuda" else torch.float32,
        ).to(self._device)
        self._model.eval()
        self._model_loaded = True
        logger.info("BLIP model loaded successfully")

    
    def generate_caption(self,image:Image.Image) -> str:

        self._ensure_loaded()
        image_rgb = self._preprocessor.prepare(image) # Resize, Convert RGB, Pad,....
        inputs = self._processor(
            images=image_rgb,
            return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                num_beams=settings.num_beams, # If num_beams = 4 then, The model explores 4 possible captions and picks the best.
                min_length=settings.min_length,
                repetition_penalty=settings.repetition_penalty
            ) # output: [101, 2054, 2003, 102]

        # Decode
        raw_caption: str  = self._processor.decode(
            output_ids[0],
            skip_special_tokens=True
        ) # output:"  a dog running through a field "

        caption = self._postprocessor.clean(raw_caption) # output: "A dog running through a field."
        logger.debug("Generated caption: %s", caption) # Only appears when: LOG_LEVEL=DEBUG
        return caption
    

    def caption_batch(self,images: list[Image.Image]) -> list[str]:

        self._ensure_loaded()

        prepared = [self._preprocessor.prepare(img) for img in images]
        inputs = self._processor(
            images=prepared,
            return_tensors="pt",
            padding=True
        ).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                num_beams=settings.num_beams,
                min_length=settings.min_length,
                repetition_penalty=settings.repetition_penalty
            )

        captions = self._processor.batch_decode(output_ids, skip_special_tokens=True)
        return [self._postprocessor.clean(c) for c in captions]

