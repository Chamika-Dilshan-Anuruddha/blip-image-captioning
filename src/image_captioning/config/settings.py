""" Application settings and constants using Pydantic"""
# This pattern is very common in production ML applications because it separates code from configuration, 
# making it easy to switch models, devices, logging levels, and UI settings without changing the source code.
# we can overrid thsease values if we want.

from __future__ import annotations
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # This will reads .env file key values.
    # Ex: Anywhere in the project, 
    # from image_captioning.config.settings import settings
    # print(settings.model_name) --> blip2 (if .env has MODEL_NAME=blip2)
    # That mens settings values will override by .env values (.env values win)
    # Pydantic automatically maps 'MODEL_NAME' in .env --> 'model_name' in settings.py
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    model_name: str = Field(
        default="blip",
        description="Which model backend to use: 'blip' or 'blip2' "
    )

    blip_model_id: str = Field(
        default="Salesforce/blip-image-captioning-large",
        description="HuggingFace model hub ID for BLIP"
    )

    blip2_model_id: str = Field(
        default="Salesforce/blip2-opt-2.7b",
        description="HuggingFace model hub ID for BLIP-2"
    )

    device: str | None = Field(
        default=None,
        description="Force a specific device ('cuda', 'mps', 'cpu'). Auto-detected when None."
    )

    image_max_size: int = Field(
        default=1024,
        description="Maximum width or height (pixels) before resizing"
    )

    image_min_size: int = Field(
        default=224,
        description="Minimum width or height (pixels) before padding"
    )

    max_new_tokens: int = Field(
        default=10,
        description="Maximum number of tokens to generate for a caption"
    )

    num_beams: int = Field(
        default=4,
        description="Beam search width - higher = better quality but slower"
    )

    min_length: int = Field(
        default=5,
        description="Minimum caption length in tokens"
    )

    repetition_penalty: float = Field(
        default=1.5,
        description="Penalise repeated n-grams in generated captions"
    )

    gradio_server_port: int = Field(
        default=7860,
        description="Port for the Gradio app",
    )

    gradio_share: bool = Field(
        default=False,
        description="Create a public Gradio share link"
    )
    
    gradio_theme: str = Field(
        default="soft",
        description="Gradio built-in theme name"
    )

    log_level: str = Field(
        default="INFO",
        description= "Python logging level"
    )

settings = Settings()
