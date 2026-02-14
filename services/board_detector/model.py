"""Board detector model definition and loading utilities.

Handles YOLO26 model instantiation, weight loading from local paths
or ClearML model registry. No FastAPI or training loop inside.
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


class BoardDetectorModel:
    """YOLO26 board detection model wrapper.

    Provides model loading from local path or ClearML registry,
    and batch prediction with structured output.

    Parameters
    ----------
    model_path : str
        Path to YOLO model weights file or model name.

    """

    def __init__(self, model_path: str = "yolo26n.pt"):
        self.model_path = model_path
        self.model: YOLO | None = None
        self.class_names: dict[int, str] = {}

    def load(self) -> None:
        """Load the YOLO model from the specified path."""
        logger.info("Loading board detector model: %s", self.model_path)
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
        iou: float = 0.7,
        imgsz: int = 640,
    ) -> list[dict[str, Any]]:
        """Run batch prediction on a list of images.

        Parameters
        ----------
        images : list
            List of images (numpy arrays, file paths, or PIL Images).
        conf : float
            Confidence threshold for detections.
        iou : float
            IoU threshold for NMS.
        imgsz : int
            Input image size for the model.

        Returns
        -------
        list[dict[str, Any]]
            List of prediction results, one dict per image.
            Each dict contains 'detections' list with bbox,
            confidence, class_id, and class_name.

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
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )

        batch_results = []
        for result in results:
            detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    detections.append(
                        {
                            "bbox": box.xyxy[0].tolist(),
                            "confidence": float(box.conf[0]),
                            "class_id": int(box.cls[0]),
                            "class_name": self.class_names.get(
                                int(box.cls[0]), "unknown"
                            ),
                        }
                    )
            batch_results.append({"detections": detections})

        return batch_results

    @classmethod
    def from_clearml(cls, model_id: str) -> "BoardDetectorModel":
        """Load model weights from ClearML model registry.

        Parameters
        ----------
        model_id : str
            ClearML model ID to download weights from.

        Returns
        -------
        BoardDetectorModel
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
