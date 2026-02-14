"""Piece recognizer FastAPI inference service.

Loads the piece classification model at startup and exposes
a POST /predict_batch endpoint for batch inference.

Usage:
    uvicorn services.piece_recognizer.inference:app --host 0.0.0.0 --port 8003
"""

import os
import sys

# Ensure project root is in path for absolute imports
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.piece_recognizer.model import PieceRecognizerModel
from shared.config import shared_config
from shared.utils import decode_base64_image, get_logger


logger = get_logger(__name__)

# Global model instance
_model: PieceRecognizerModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global _model
    model_path = os.environ.get(
        "PIECE_RECOGNIZER_MODEL_PATH",
        shared_config.PIECE_RECOGNIZER_MODEL_PATH,
    )
    if not model_path:
        logger.warning(
            "PIECE_RECOGNIZER_MODEL_PATH not set. "
            "Service starts without a model."
        )
        yield
        return

    logger.info(
        "Initializing piece recognizer model: %s", model_path
    )
    _model = PieceRecognizerModel(model_path=model_path)
    _model.load()
    logger.info("Piece recognizer model ready for inference.")
    yield
    _model = None


app = FastAPI(
    title="Chess AI - Piece Recognizer",
    description=(
        "Chess piece classification service. "
        "Accepts square crop images and returns piece "
        "classification with confidence scores."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --- Request/Response schemas ---


class ImageInput(BaseModel):
    """Single image input as base64-encoded string."""

    image_b64: str = Field(
        ...,
        description="Base64-encoded square crop image (JPEG/PNG)",
    )


class PredictBatchRequest(BaseModel):
    """Batch prediction request."""

    images: list[ImageInput] = Field(
        ...,
        description="List of base64-encoded square crop images",
    )
    conf: float = Field(
        0.25,
        ge=0.0,
        le=1.0,
        description="Confidence threshold",
    )
    imgsz: int = Field(224, ge=32, description="Input image size")


class Top5Prediction(BaseModel):
    """A single top-5 classification prediction."""

    class_id: int = Field(..., description="Class index")
    class_name: str = Field(..., description="Class name")
    confidence: float = Field(
        ..., description="Classification confidence"
    )


class PieceResult(BaseModel):
    """Classification result for a single square crop."""

    piece: str = Field(..., description="Predicted piece type")
    class_id: int = Field(..., description="Class index")
    confidence: float = Field(
        ..., description="Top-1 confidence score"
    )
    top5: list[Top5Prediction] = Field(
        default_factory=list,
        description="Top-5 predictions with scores",
    )


class PredictBatchResponse(BaseModel):
    """Batch prediction response."""

    results: list[PieceResult]


# --- Endpoints ---


@app.post("/predict_batch", response_model=PredictBatchResponse)
async def predict_batch(request: PredictBatchRequest):
    """Run batch piece classification on multiple square crops.

    Accepts a list of base64-encoded square crop images and
    returns piece classification for each image.
    """
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. "
                "Set PIECE_RECOGNIZER_MODEL_PATH."
            ),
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
        imgsz=request.imgsz,
    )

    return PredictBatchResponse(results=results)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy" if _model is not None else "no_model",
        "model_loaded": _model is not None,
        "service": "piece_recognizer",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8003)
