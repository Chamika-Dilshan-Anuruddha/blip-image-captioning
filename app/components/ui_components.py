""" Reusable Gradio UI blocks and helper buiders"""

from __future__ import annotations

import gradio as gr

def build_header(title: str, description: str) -> None:
    """ Creates a title and description at the top of the interface. """
    gr.Markdown(
        f"""
            # {title}
            {description}
        """
    )

def build_model_selector(choices: list[str], default: str = "blip") -> gr.Radio:
    """ Creates radio buttons for model selection. """
    return gr.Radio(
        choices=choices,
        value=default,
        label="Model",
        info="BLIPP is faster; BLIP-2 produces richer captions but requires more memory."
    )

def build_image_input() -> gr.Image:
    """ Creates an image upload widget. """
    return gr.Image(
        type="pil", # Uploaded image becomes a PIL Image object.
        label="Upload an image",
        sources=["upload", "webcam", "clipboard"]  # user can upload a file, take a webcam photo, paste from clipboard
    )

def build_caption_output() -> gr.Textbox:
    """ Creates the caption output box. """
    return gr.Textbox(
        label="Generated Caption",
        placeholder="Caption will appear here...",
        interactive=False,    # User cannot edit it.
        lines=3
    )

def build_advanced_settings() -> tuple[gr.Slider, gr.Slider, gr.Checkbox]:
    """ Creates advanced settings inside an accordion. """
    with gr.Accordion("Advanced settings", open=False):
        max_tokens = gr.Slider(
            minimum=10,
            maximum=150,
            value=50,
            step=5,
            label="Max new tokens",
            info="Controls caption length."
        )
        num_beams = gr.Slider(
            minimum=1,
            maximum=8,
            value=4,
            step=1,
            label="Beam width",
            info="Higher = better quality, slower speed."
        )
        strip_prefix = gr.Checkbox(
            value=False,
            label="Strip 'a photo of' prefix",
            info="Remove the boilerplate BLIP prefix when present."
        )
        return max_tokens, num_beams, strip_prefix
    
def build_examples(example_paths: list[str]) -> gr.Examples:
    """ Creates a list of example images. """
    return gr.Examples(
        examples=example_paths,
        inputs=gr.Image(type="pil"),
        label="Example images"
    )


