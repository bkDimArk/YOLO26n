"""Piece recognizer model definition and loading utilities.

Handles model instantiation and weight loading for chess piece
classification. Loads from local paths or ClearML model registry.
No FastAPI or training loop inside.
"""

import os
import sys
from typing import Any

# Ensure project root is in path for absolute imports
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)

from ultralytics import YOLO

from shared.utils import get_logger


logger = get_logger(__name__)

# Model registry identifier in ClearML
MODEL_REGISTRY_NAME = "piece_recognizer_model"


class PieceRecognizerModel:
    """Chess piece classification model wrapper.

    Classifies individual chess pieces on board squares.
    Provides model loading from local path or ClearML registry,
    and batch prediction with structured output.

    Parameters
    ----------
    model_path : str
        Path to YOLO model weights file or model name.

    """

    def __init__(self, model_path: str = ""):
        self.model_path = model_path
        self.model: YOLO | None = None
        self.class_names: dict[int, str] = {}

    def load(self) -> None:
        """Load the YOLO model from the specified path."""
        if not self.model_path:
            raise ValueError(
                "No model path configured for piece recognizer. "
                "Set PIECE_RECOGNIZER_MODEL_PATH env var or pass "
                "a path to the constructor."
            )
        logger.info(
            "Loading piece recognizer model: %s", self.model_path
        )
        self.model = YOLO(self.model_path)
        if hasattr(self.model.model, "names"):
            self.class_names = self.model.model.names
        logger.info(
            "Model loaded successfully. Classes: %s",
            self.class_names,
        )

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def predict(
        self,
        images: list,
        conf: float = 0.25,
        imgsz: int = 224,
    ) -> list[dict[str, Any]]:
        """Run batch classification on a list of square crops.

        Parameters
        ----------
        images : list
            List of images (numpy arrays, file paths, or PIL Images).
            Typically 64 square crops per board.
        conf : float
            Confidence threshold for predictions.
        imgsz : int
            Input image size for the model.

        Returns
        -------
        list[dict[str, Any]]
            List of classification results per image. Each dict
            contains 'piece' (class name), 'class_id', 'confidence',
            and 'top5' with the top-5 predictions.

        Raises
        ------
        RuntimeError
            If model has not been loaded yet.

        """
        if self.model is None:
            raise RuntimeError(
                "Model not loaded. Call load() first."
            )

        results = self.model.predict(
            source=images,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )

        batch_results = []
        for result in results:
            probs = result.probs
            if probs is not None:
                top1_idx = int(probs.top1)
                top5_indices = probs.top5
                batch_results.append(
                    {
                        "piece": self.class_names.get(
                            top1_idx, "unknown"
                        ),
                        "class_id": top1_idx,
                        "confidence": float(probs.top1conf),
                        "top5": [
                            {
                                "class_id": int(idx),
                                "class_name": self.class_names.get(
                                    int(idx), "unknown"
                                ),
                                "confidence": float(
                                    probs.data[idx]
                                ),
                            }
                            for idx in top5_indices
                        ],
                    }
                )
            else:
                batch_results.append(
                    {
                        "piece": "unknown",
                        "class_id": -1,
                        "confidence": 0.0,
                        "top5": [],
                    }
                )

        return batch_results

    @classmethod
    def from_clearml(
        cls, model_id: str
    ) -> "PieceRecognizerModel":
        """Load model weights from ClearML model registry.

        Parameters
        ----------
        model_id : str
            ClearML model ID to download weights from.

        Returns
        -------
        PieceRecognizerModel
            Model instance with loaded weights.

        """
        from clearml import InputModel

        input_model = InputModel(model_id=model_id)
        weights_path = input_model.get_weights()
        logger.info(
            "Downloaded model from ClearML: %s -> %s",
            model_id,
            weights_path,
        )

        instance = cls(model_path=weights_path)
        instance.load()
        return instance
