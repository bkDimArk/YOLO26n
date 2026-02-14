"""Piece recognizer training pipeline.

Runs the piece classification training with ClearML experiment
tracking. Classifies individual chess pieces on each square of
a perspective-corrected board image.

ClearML project: Chess AI/pieces
Model: piece_recognizer_model
Artifacts: ./artifacts/piece_recognizer/

Usage:
    PYTHONPATH=. uv run services/piece_recognizer/train.py
"""

import os
import sys

# Ensure project root is in path for absolute imports
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)

from clearml import Task  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from shared.config import shared_config  # noqa: E402
from shared.utils import get_logger  # noqa: E402

logger = get_logger(__name__)

# ------------------------------------------------------------------
# ClearML configuration
# ------------------------------------------------------------------
CLEARML_PROJECT = "Chess AI/pieces"
CLEARML_TASK_NAME = "piece-recognizer-train"
MODEL_REGISTRY_NAME = "piece_recognizer_model"
ARTIFACT_DIR = os.path.join(
    os.getcwd(), "artifacts", "piece_recognizer"
)

# ------------------------------------------------------------------
# Default hyper-parameters (connected to ClearML UI for override)
# ------------------------------------------------------------------
args_task = {
    "model_name": "yolo26n-cls",  # classification model for pieces
    "model_registry_name": MODEL_REGISTRY_NAME,
}

args_data = {
    # TODO: Set MinIO prefix or local path for piece recognition dataset
    "dataset_path": "",  # e.g. "chess-pieces-cls/"
    "train_ratio": 0.8,
    "val_ratio": 0.2,
    "test_ratio": None,
}

args_train = {
    "epochs": 100,
    "batch": 64,
    "imgsz": 224,  # smaller images for classification
    "patience": 20,
    "device": None,
    "workers": 8,
    "optimizer": "auto",
    "lr0": 0.001,
    "lrf": 0.0001,
    "augment": True,
    "cache": True,
    "save": True,
    "save_period": -1,
    "pretrained": True,
    "exist_ok": True,
    "verbose": True,
    "amp": True,
    "val": True,
}

args_val = {
    "batch": 32,
    "conf": 0.25,
    "imgsz": 224,
    "device": None,
    "plots": True,
}


def main():
    """Run piece recognizer training pipeline."""
    logger.info("=== Piece Recognizer Training ===")
    logger.info("ClearML project: %s", CLEARML_PROJECT)

    # --- ClearML initialisation --------------------------------
    task = Task.init(
        project_name=CLEARML_PROJECT,
        task_name=CLEARML_TASK_NAME,
        reuse_last_task_id=False,
        auto_connect_frameworks={"pytorch": False, "matplotlib": False},
    )
    task.set_tags(["piece-recognition", "classification"])

    # Connect params so they are editable in ClearML UI
    task.connect(args_task, name="1_Task")
    task.connect(args_data, name="2_Data")
    task.connect(args_train, name="3_Training")
    task.connect(args_val, name="4_Validation")

    # --- Dataset -----------------------------------------------
    dataset_path = args_data["dataset_path"]
    if not dataset_path:
        raise ValueError(
            "No dataset path configured. "
            "Set args_data/dataset_path in ClearML UI or in this file. "
            "TODO: integrate MinIO download for piece recognition data."
        )

    # For classification, dataset_path IS the data directory
    # (with train/val/test subdirectories of class folders)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}. "
            "Ensure the dataset is in YOLO classification format "
            "(class-per-folder structure)."
        )

    # --- Model -------------------------------------------------
    model_name = args_task["model_name"]
    if not model_name.endswith(".pt"):
        model_name = f"{model_name}.pt"

    logger.info("Loading model: %s", model_name)
    model = YOLO(model_name)

    # --- Train -------------------------------------------------
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    logger.info("Starting training (%d epochs)", args_train["epochs"])
    model.train(
        data=dataset_path,
        project=ARTIFACT_DIR,
        name=CLEARML_TASK_NAME,
        **args_train,
    )

    # --- Validate ----------------------------------------------
    logger.info("Running validation")
    model.val(data=dataset_path, **args_val)

    logger.info("Piece recognizer training complete.")
    logger.info("Artifacts saved to: %s", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
