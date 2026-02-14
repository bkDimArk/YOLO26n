"""Corner detector FastAPI inference service.

Loads the corner detection model at startup and exposes
a POST /predict_batch endpoint for batch inference.

Usage:
    uvicorn services.corner_detector.inference:app --host 0.0.0.0 --port 8002
"""

import os
import sys

# Ensure project root is in path for absolute imports
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.corner_detector.model import CornerDetectorModel
from shared.config import shared_config
from shared.utils import decode_base64_image, get_logger


logger = get_logger(__name__)

# Global model instance
_model: CornerDetectorModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global _model
    model_path = os.environ.get(
        "CORNER_DETECTOR_MODEL_PATH",
        shared_config.CORNER_DETECTOR_MODEL_PATH,
    )
    if not model_path:
        logger.warning(
            "CORNER_DETECTOR_MODEL_PATH not set. "
            "Service starts without a model."
        )
        yield
        return

    logger.info(
        "Initializing corner detector model: %s", model_path
    )
    _model = CornerDetectorModel(model_path=model_path)
    _model.load()
    logger.info("Corner detector model ready for inference.")
    yield
    _model = None


app = FastAPI(
    title="Chess AI - Corner Detector",
    description=(
        "Chess board corner detection service. "
        "Accepts board crop images and returns four "
        "perspective corner keypoints per board."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --- Request/Response schemas ---


class ImageInput(BaseModel):
    """Single image input as base64-encoded string."""

    image_b64: str = Field(
        ..., description="Base64-encoded board crop image (JPEG/PNG)"
    )


class PredictBatchRequest(BaseModel):
    """Batch prediction request."""

    images: list[ImageInput] = Field(
        ..., description="List of base64-encoded board crop images"
    )
    conf: float = Field(
        0.25, ge=0.0, le=1.0, description="Confidence threshold"
    )
    iou: float = Field(
        0.7, ge=0.0, le=1.0, description="IoU threshold for NMS"
    )
    imgsz: int = Field(640, ge=32, description="Input image size")


class CornerPoint(BaseModel):
    """A single corner keypoint."""

    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")


class Detection(BaseModel):
    """Single detection result (bounding box)."""

    bbox: list[float] = Field(
        ..., description="Bounding box [x1, y1, x2, y2]"
    )
    confidence: float = Field(
        ..., description="Detection confidence"
    )
    class_id: int = Field(..., description="Class index")
    class_name: str = Field(..., description="Class name")


class ImageResult(BaseModel):
    """Corner detection results for a single image."""

    corners: list[list[list[float]]] = Field(
        default_factory=list,
        description=(
            "Detected corner sets. Each set is a list of "
            "[x, y] keypoints for one board."
        ),
    )
    detections: list[Detection] = Field(
        default_factory=list,
        description="Bounding box detections (if any)",
    )


class PredictBatchResponse(BaseModel):
    """Batch prediction response."""

    results: list[ImageResult]


# --- Endpoints ---


@app.post("/predict_batch", response_model=PredictBatchResponse)
async def predict_batch(request: PredictBatchRequest):
    """Run batch corner detection on multiple board crop images.

    Accepts a list of base64-encoded board crop images and
    returns corner keypoints for each image.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Set CORNER_DETECTOR_MODEL_PATH.",
        )

    try:
        images = [
            decode_base64_image(img.image_b64)
            for img in request.images
        ]
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Invalid image data: {e}"
        )

    results = _model.predict(
        images=images,
        conf=request.conf,
        iou=request.iou,
        imgsz=request.imgsz,
    )

    return PredictBatchResponse(results=results)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy" if _model is not None else "no_model",
        "model_loaded": _model is not None,
        "service": "corner_detector",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
