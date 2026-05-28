# This is a Python package design pattern used to create a clean public API for your module.
# Without this Users would need: from image_captioning.utils.logger import get_logger
# With this They can simply do: from image_captioning.utils import get_logger

from image_captioning.utils.logger import get_logger
from image_captioning.utils.device import get_device


# __all__ : This defines: “What should be publicly exported from this package.”
# from image_captioning.utils import * : Only these names will be imported.
__all__ = ["get_logger", "get_device"]