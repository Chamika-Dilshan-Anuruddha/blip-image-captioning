""" Shared pytest fixtures for the image-captioning test suit.
Creates sample images for testing"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

@pytest.fixture(scope="session")
def sample_rgb_image() -> Image.Image:
    return Image.new("RGB", (128,128),color=(100,149,237))

@pytest.fixture(scope="session")
# RGB has transparency component more than RGB
def sample_rgba_image() -> Image.Image:
    return Image.new("RGBA", (64,64), color=(255,0,0,128))

@pytest.fixture(scope="session")
def sample_grayscale_image() -> Image.Image:
    return Image.new("L", (64,64),color=128)

@pytest.fixture(scope="session")
def tiny_image() -> Image.Image:
    return Image.new("RGB", (50,50), color=(255,255,255))

@pytest.fixture(scope="session")
def large_image() -> Image.Image:
    return Image.new("RGB", (2048,1024),color=(0,128,0))

@pytest.fixture(scope="session")
def sample_image_path(temp_path_factory, sample_rgb_image) -> Path:
    path = temp_path_factory.mktemp("images")/"sample.jpg"
    sample_rgb_image.save(path)
    return path
