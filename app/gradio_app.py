""" Gradio web UI entry point for the image-captioning pipeline"""

from __future__ import annotations

import gradio as gr
from PIL import Image

from app.components import (
    build_advanced_settings,
    build_caption_output,
    build_header,
    build_image_input,
    build_model_selector
)

from image_captioning.config import settings
from image_captioning.model import BLIPCaptioner,BLIP2Captioner
from image_captioning.pipeline import PostProcessor
from image_captioning.utils import get_logger

logger = get_logger(__name__)

# ______________________ Cached captioner instances _____________________________
# Stores already-loaded models.
_captioners: dict = {}

def _get_captioner(model_name: str):
    if model_name not in _captioners:
        logger.info("Initialising captioner: %s", model_name)
        if model_name == "blip":
            _captioners[model_name] = BLIPCaptioner()
        elif model_name == "blip2":
            _captioners[model_name] = BLIP2Captioner()
        else:
            raise ValueError(f"Unknown model: {model_name!r}")
    return _captioners[model_name]

# ______________________ Prediction function _____________________________

# Gradio calls this when the user clicks the button.
def predict( image: Image.Image | None, model_name: str, max_tokens: int, num_beams: int, strip_prefix: bool) -> str:
    if image is None:
        return "Please upload an image first"
    try:
        captioner = _get_captioner(model_name)
        settings.max_new_tokens = int(max_tokens)

        settings.num_beams = int(num_beams)
        raw = captioner.generate_caption(image)

        postprocessor = PostProcessor(strip_blip_prefix=strip_prefix)
        return postprocessor.clean(raw)
    except Exception as e:
        logger.exception("Caption generation failed")
        return f"Error: {e}"
    

# ______________________ Gradio Interface _____________________________

def build_app() -> gr.Blocks:
    # This is the root UI container.
    with gr.Blocks(title="Image Captioning") as demo:
        build_header(
            title= "Image Captioning",
            description=(
                "Upload any image and get ad AI-generated caption using BLIP or BLIP-2."
            ),
        )

        # Creates two side-by-side columns.
        with gr.Row():
            with gr.Column(scale=1):
                image_input = build_image_input()
                
            with gr.Column(scale=1):
                caption_output = build_caption_output()
                model_selector = build_model_selector(
                    choices=["blip", "blip2"],
                    default=settings.model_name
                )
                max_tokens, num_beams, strip_prefix = build_advanced_settings()
                submit_btn = gr.Button("Generate Caption", variant="primary")
                gr.Markdown("### How it works")
                gr.Markdown(
                    "- **BLIP** -- fast, great for everyday photos.\n"
                    "- **BLIP-2** -- richer descriptions, requires more GPU memory.\n"
                    "- Use *Advanced settings* to tweak caption length and quality."
                )
        inputs = [image_input, model_selector, max_tokens, num_beams, strip_prefix]
        submit_btn.click(
            fn=predict,
            inputs=inputs,
            outputs=caption_output
        )

        # When image changes -> Automatically generate caption (without pressing button.)
        image_input.change(
            fn=predict,
            inputs=inputs,
            outputs=caption_output
        )

    return demo


# ______________________ Entry point _____________________________

if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_port=settings.gradio_server_port,
        share=settings.gradio_share,
        theme=settings.gradio_theme
    )