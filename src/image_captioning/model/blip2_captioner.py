""" BLIP-2 captioner - uses a frozen large langae model fused with a vision encoder."""

from __future__ import annotations

import torch
from PIL import Image
from transformers import Blip2ForConditionalGeneration, Blip2Processor

from image_captioning.config import settings
from image_captioning.model import BaseCaptioner
from image_captioning.pipeline import PostProcessor, PreProcessor
from image_captioning.utils import get_logger

logger = get_logger(__name__)

class BLIP2Captioner(BaseCaptioner):

    def __init__(self, model_id: str | None = None, device: str | None = None, load_in_8bit: bool = False) -> None:
        super().__init__(device=device)
        self.model_id = model_id or settings.blip2_model_id
        self.load_in_8bit = load_in_8bit
        self._processor: Blip2Processor | None = None
        self._model: Blip2ForConditionalGeneration | None = None
        self._preprocessor = PreProcessor()
        self._postprocessor = PostProcessor()

    def load_model(self) -> None:
        logger.info("Loading BLIP-2 model: %s (8-bit=%s)", self.model_id, self.load_in_8bit)  

        self._processor = Blip2Processor.from_pretrained(self.model_id)  

        model_kwargs: dict = {}
        if self._device.type == "cuda":
            if self.load_in_8bit: # Smaller memory usage and Faster loading
                model_kwargs["load_in_8bit"] = True
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float32
        
        self._model =Blip2ForConditionalGeneration.from_pretrained(
            self.model_id,
            **model_kwargs
        )

        # Move to device only when not using device_map="auto"
        if "device_map" not in model_kwargs:
            self._model = self._model.to(self._device)
        
        self._model.eval()
        self._model_loaded = True
        logger.info("BLIP-2 model loaded successfully")

    
    def generate_caption(self, image: Image.Image) -> str:

        self._ensure_loaded()

        image_rgb = self._preprocessor.prepare(image)

        inputs = self._processor(  # Convert image to tensors.
            images=image_rgb,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                num_beams=settings.num_beams, # If num_beams = 4 then, The model explores 4 possible captions and picks the best.
                min_length=settings.min_length,
                repetition_penalty=settings.repetition_penalty
            )
        
        raw_caption: str = self._processor.decode( #Convert token IDs into text.
            output_ids[0],
            skip_special_tokens=True
        )

        caption = self._postprocessor.clean(raw_caption)
        logger.debug("Generated caption: %s",caption)
        return caption


    def generate_caption_with_prompt(self, image: Image.Image, prompt: str) -> str:
        """ This performs Visual Quection Answring (VAQ) or prompt-guided captioning
            Ex: Prompt : "What is the color of the car"
                Image: contained a red car
                Output: "The car is red."
        """

        self._ensure_loaded()

        image_rgb = self._preprocessor.prepare(image)

        inputs = self._processor(
            images=image_rgb,
            text=prompt,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                num_beams=settings.num_beams, # If num_beams = 4 then, The model explores 4 possible captions and picks the best.
            )
        
        answer: str = self._processor.decode(
            output_ids[0],
            skip_special_tokens=True
        )

        return self._postprocessor.clean(answer)

        