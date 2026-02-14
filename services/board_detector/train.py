"""Board detector training pipeline.

Runs the YOLO26 board detection training with ClearML experiment
tracking. This module wraps the existing training pipeline from
src/train.py, preserving all training logic and ClearML configuration.

ClearML project: Chess AI/boards
Model: yolo26n (detection)
Data source: MinIO (chess-academia-boards-yolo)

Usage:
    PYTHONPATH=. uv run services/board_detector/train.py
"""

import os
import sys

# Ensure project root is in path for absolute imports
_project_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, _project_root)

from src.train import main  # noqa: E402


if __name__ == "__main__":
    main()
