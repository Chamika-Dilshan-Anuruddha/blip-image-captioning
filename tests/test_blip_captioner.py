""" Unit tets for image_captioning.model.blip_captioner."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from image_captioning.model import BLIPCaptioner


#______________________ Helpers _________________________________________

def _make_mock_captioner(device: str = "cpu") -> BLIPCaptioner:
    """ Return a BLIP Captioner whose model is mocked out."""
    captioner = BLIPCaptioner(device=device)
    captioner._model_loaded = True
    captioner._processor = MagicMock() # A MagicMock can pretend to be any object.
    captioner._model = MagicMock()

    captioner._processor.return_value = {"pixel_values": MagicMock()}
    captioner._model.generate.return_value = [[1,2,3]]
    captioner._processor.decode.return_value = "a dog playing in the park"
    return captioner


#__________________ Tests _______________________________________________
class TestBLIPCaptionerInit:
    def test_default_model_id(self):
        with patch("image_captioning.model.blip_captioner.get_device") as mock_dev:
            mock_dev.return_value = MagicMock(type="cpu")
            cap = BLIPCaptioner.__new__(BLIPCaptioner)
            cap.__init__()
        assert "blip" in cap.model_id.lower()

    def test_custom_model_id(self):
        with patch("image_captioning.model.blip_captioner.get_device"):
            cap = BLIPCaptioner(model_id="Salesforce/blip-image-captioning-base", device="cpu")
        assert cap.model_id == "Salesforce/blip-image-captioning-base"

    def test_not_loaded_initially(self):
        with patch("image_captioning.model.blip_captioner.get_device"):
            cap = BLIPCaptioner(device="cpu")
        assert not cap._model_loaded

class TestBLIPCaptionerGenerate:
    def test_generate_returns_string(self, sample_rgb_image):
        cap = _make_mock_captioner()
        result = cap.generate_caption(sample_rgb_image)
        assert isinstance(result,str)

    def test_generate_non_empty(self, sample_rgb_image):
        cap = _make_mock_captioner()
        result = cap.generate_caption(sample_rgb_image)
        assert len(result) > 0

    def test_caption_capilaised(self, sample_rgb_image):
        cap = _make_mock_captioner()
        result = cap.generate_caption(sample_rgb_image)
        assert result[0].isupper()

    def test_caption_ends_with_period(self, sample_rgb_image):
        cap = _make_mock_captioner()
        result = cap.generate_caption(sample_rgb_image)
        assert result.endswith(".")

    def test_batch_returns_list(self, sample_rgb_image):
        cap = _make_mock_captioner()
        cap._preprocessor.batch_decode.return_value = [
            "a dog playing in the park",
            "a cat on a sofa"
        ]
        result = cap.caption_batch([sample_rgb_image,sample_rgb_image])
        assert isinstance(result,list)
        assert len(result) == sample_rgb_image

@pytest.mark.slow
class TestBLIPCaptionerIntegration:
    """ Integration tests that downloaded teal model weights. Skipped in CI."""
    
    def test_real_caption_smoke(self,sample_rgb_image):
        cap = BLIPCaptioner()
        caption = cap.generate_caption(sample_rgb_image)
        assert isinstance(caption,str)
        assert len(caption) > 5