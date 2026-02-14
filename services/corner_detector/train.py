"""Corner detector training pipeline.

Runs the corner detection training with ClearML experiment tracking.
Detects the four perspective corners of a chess board given a crop
from the board detector stage.

ClearML project: Chess AI/corners
Model: corner_detector_model
Artifacts: ./artifacts/corner_detector/

Usage:
    PYTHONPATH=. uv run services/corner_detector/train.py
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
CLEARML_PROJECT = "Chess AI/corners"
CLEARML_TASK_NAME = "corner-detector-train"
MODEL_REGISTRY_NAME = "corner_detector_model"
ARTIFACT_DIR = os.path.join(os.getcwd(), "artifacts", "corner_detector")

# ------------------------------------------------------------------
# Default hyper-parameters (connected to ClearML UI for override)
# ------------------------------------------------------------------
args_task = {
    "model_name": "yolo26n-pose",  # keypoint model for corners
    "model_registry_name": MODEL_REGISTRY_NAME,
}

args_data = {
    # TODO: Set MinIO prefix or local path for corner detection dataset
    "dataset_path": "",  # e.g. "chess-corners-yolo/"
    "train_ratio": 0.8,
    "val_ratio": 0.2,
    "test_ratio": None,
}

args_train = {
    "epochs": 100,
    "batch": 32,
    "imgsz": 640,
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
    "batch": 16,
    "conf": 0.25,
    "iou": 0.7,
    "imgsz": 640,
    "device": None,
    "plots": True,
}


def main():
    """Run corner detector training pipeline."""
    logger.info("=== Corner Detector Training ===")
    logger.info("ClearML project: %s", CLEARML_PROJECT)

    # --- ClearML initialisation --------------------------------
    task = Task.init(
        project_name=CLEARML_PROJECT,
        task_name=CLEARML_TASK_NAME,
        reuse_last_task_id=False,
        auto_connect_frameworks={"pytorch": False, "matplotlib": False},
    )
    task.set_tags(["corner-detection", "keypoints"])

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
            "TODO: integrate MinIO download for corner detection data."
        )

    data_yaml = os.path.join(dataset_path, "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"data.yaml not found at {data_yaml}. "
            "Ensure the dataset is in YOLO format."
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
        data=data_yaml,
        project=ARTIFACT_DIR,
        name=CLEARML_TASK_NAME,
        **args_train,
    )

    # --- Validate ----------------------------------------------
    logger.info("Running validation")
    model.val(data=data_yaml, **args_val)

    logger.info("Corner detector training complete.")
    logger.info("Artifacts saved to: %s", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
