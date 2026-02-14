"""Corner detector model definition and loading utilities.

Handles model instantiation and weight loading for chess board
corner detection. Loads from local paths or ClearML model registry.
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
MODEL_REGISTRY_NAME = "corner_detector_model"


class CornerDetectorModel:
    """Chess board corner detection model wrapper.

    Detects the four perspective corners of a chess board
    given a cropped board image. Provides model loading from
    local path or ClearML registry, and batch prediction.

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
                "No model path configured for corner detector. "
                "Set CORNER_DETECTOR_MODEL_PATH env var or pass "
                "a path to the constructor."
            )
        logger.info(
            "Loading corner detector model: %s", self.model_path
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
        iou: float = 0.7,
        imgsz: int = 640,
    ) -> list[dict[str, Any]]:
        """Run batch corner prediction on a list of board crops.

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
            List of prediction results per image. Each dict
            contains 'corners' (list of [x, y] keypoints) and
            optionally 'detections' with bounding boxes.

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
            corners: list[list[float]] = []
            detections: list[dict[str, Any]] = []

            # Extract keypoints if available (pose/keypoint model)
            if result.keypoints is not None:
                for kpts in result.keypoints.data:
                    # Each keypoint: [x, y, confidence]
                    corners.append(
                        [
                            [float(kp[0]), float(kp[1])]
                            for kp in kpts
                            if float(kp[2]) > conf
                        ]
                    )

            # Extract bounding boxes if available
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

            batch_results.append(
                {
                    "corners": corners,
                    "detections": detections,
                }
            )

        return batch_results

    @classmethod
    def from_clearml(
        cls, model_id: str
    ) -> "CornerDetectorModel":
        """Load model weights from ClearML model registry.

        Parameters
        ----------
        model_id : str
            ClearML model ID to download weights from.

        Returns
        -------
        CornerDetectorModel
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
