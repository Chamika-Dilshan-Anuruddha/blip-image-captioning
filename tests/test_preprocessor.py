""" Unit test for image_captioning.pipeline.preprocessor."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from image_captioning.pipeline import PreProcessor

class TestPreprocessor:

    def setup_method(self):
        # Runs BEFORE every test., So each test gets a fresh instance of preprocessor:
        self.preprocessor = PreProcessor(max_size=512, min_size=224)

    # ______ Mode conversion __________________________________________

    def test_rgb_image_unchanged_mode(self, sample_rgb_image):
        result = self.preprocessor.prepare(sample_rgb_image)
        assert result.mode == "RGB"
    
    def test_rgba_converted_to_rgb(self, sample_rgba_image):
        result = self.preprocessor.prepare(sample_rgba_image)
        assert result.mode == "RGB"

    def test_grayscale_converted_to_rgb(self, sample_grayscale_image):
        result = self.preprocessor.prepare(sample_grayscale_image)
        assert result.mode == "RGB"

    # ______ Resize / downscale __________________________________________

    def test_large_image_downscaled(self,large_image):
        result = self.preprocessor.prepare(large_image)
        assert max(result.size) <= 512

    def test_large_image_aspect_ratio_preserved(self, large_image):
        result = self.preprocessor.prepare(large_image)
        orig_ratio = large_image.width / large_image.height
        result_ratio = result.width / result.height
        assert abs(orig_ratio - result_ratio) < 0.05

    def test_normal_image_not_upscaled(self, sample_rgb_image):
        result = self.preprocessor.prepare(sample_rgb_image)
        assert result.size == sample_rgb_image.size

    # ______ Padding __________________________________________

    def test_tiny_image_padded(self, tiny_image):
        result = self.preprocessor.prepare(tiny_image)
        assert min(result.size) >= 224

    # ______ Loading from path __________________________________________

    def test_load_from_path(self, sample_image_path):
        result = self.preprocessor.load_from_path(sample_image_path)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"
    
    def test_missing_path_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self.preprocessor.load_from_path(tmp_path / "nonexistent.jpg")

    # ______ PIL Image passthrough__________________________________________

    def test_pil_image_accepted_directly(self, sample_rgb_image):
        result = self.preprocessor.prepare(sample_rgb_image)
        assert isinstance(result, Image.Image)


    