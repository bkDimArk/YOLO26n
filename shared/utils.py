"""Shared utilities for Chess AI services.

Common image preprocessing, base64 handling, and helper functions
used across board_detector, corner_detector, and piece_recognizer.
"""

import base64
import io
import logging
import sys

import numpy as np
from PIL import Image


def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance.

    Parameters
    ----------
    name : str
        The logger name, typically __name__.

    Returns
    -------
    logging.Logger
        Configured logger with stdout handler.

    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    return logger


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64-encoded image string to numpy array (RGB).

    Parameters
    ----------
    b64_string : str
        Base64-encoded image data.

    Returns
    -------
    np.ndarray
        Image as RGB numpy array with shape (H, W, 3).

    """
    image_data = base64.b64decode(b64_string)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    return np.array(image)


def encode_image_base64(
    image: np.ndarray,
    fmt: str = "JPEG",
) -> str:
    """Encode a numpy array image to base64 string.

    Parameters
    ----------
    image : np.ndarray
        Image as numpy array (RGB).
    fmt : str
        Output image format (default: JPEG).

    Returns
    -------
    str
        Base64-encoded image string.

    """
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=fmt)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def preprocess_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
) -> np.ndarray:
    """Resize image to target size for model input.

    Parameters
    ----------
    image : np.ndarray
        Input image as numpy array.
    target_size : tuple[int, int]
        Target (width, height) for resizing.

    Returns
    -------
    np.ndarray
        Resized image as numpy array.

    """
    pil_image = Image.fromarray(image)
    pil_image = pil_image.resize(target_size, Image.BILINEAR)
    return np.array(pil_image)
