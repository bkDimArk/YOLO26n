"""Train YOLO on chess-board dataset from MinIO with ClearML logging.

Pipeline:
  1. Download YOLO-format dataset from MinIO
  2. Fix data.yaml paths
  3. Train YOLO26n
  4. Validate
  5. Run predictions on test set
  6. Log everything to ClearML

Usage:
    PYTHONPATH=. uv run src/train_minio_chess.py
"""

import os

# Workaround: Windows may block multiprocessing pipes used by Ultralytics
# for label caching. Limiting threads to 1 avoids the issue.
os.environ["YOLO_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Cloudflare Access patch (must be before any ClearML import)
# ---------------------------------------------------------------------------
_cf_id = os.getenv("CF_ACCESS_CLIENT_ID", "")
_cf_secret = os.getenv("CF_ACCESS_CLIENT_SECRET", "")

if _cf_id and _cf_secret:
    import requests

    _original_request = requests.Session.request

    def _patched_request(self, method, url, **kwargs):
        headers = kwargs.get("headers", {}) or {}
        if "multiagent.vision" in str(url):
            headers["CF-Access-Client-Id"] = _cf_id
            headers["CF-Access-Client-Secret"] = _cf_secret
        kwargs["headers"] = headers
        return _original_request(self, method, url, **kwargs)

    requests.Session.request = _patched_request  # type: ignore[assignment]

from minio import Minio
from rich import print
from ultralytics import YOLO

# Patch Ultralytics internal NUM_THREADS to avoid WinError 5 on pipes
import ultralytics.data.dataset as _ds  # type: ignore[import-untyped]

_ds.NUM_THREADS = 1

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET = os.getenv("MINIO_BUCKET_NAME", "training-service-test")
MINIO_PREFIX = os.getenv("MINIO_PREFIX", "chess-academia-boards-yolo/")
MINIO_SECURE = os.getenv("MINIO_SECURE", "true").lower() == "true"

DATASET_DIR = os.path.join(os.getcwd(), "dataset-chess")
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo26n.pt")
DEVICE = "0" if torch.cuda.is_available() else "cpu"

# Training params (reduced for CPU)
EPOCHS = int(os.getenv("TRAIN_EPOCHS", "10"))
BATCH = int(os.getenv("TRAIN_BATCH", "8"))
IMGSZ = int(os.getenv("TRAIN_IMGSZ", "640"))
WORKERS = int(os.getenv("TRAIN_WORKERS", "0"))  # 0 avoids WinError 5 on pipes

# ClearML
CLEARML_PROJECT = "Test/MinIO-YOLO-Pipeline"
CLEARML_TASK_NAME = "train-chess-board-yolo26n"


# ---------------------------------------------------------------------------
# MinIO download (low concurrency with retries)
# ---------------------------------------------------------------------------
def download_dataset_from_minio() -> str:
    """Download YOLO-format dataset from MinIO."""
    # Skip re-download if dataset already present
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    if os.path.exists(yaml_path):
        print(f"[green]Dataset already present at {DATASET_DIR}, skipping download[/green]")
        return DATASET_DIR

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )

    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    os.makedirs(DATASET_DIR, exist_ok=True)

    objects = list(
        client.list_objects(MINIO_BUCKET, prefix=MINIO_PREFIX, recursive=True)
    )
    print(f"[cyan]Found {len(objects)} objects in MinIO[/cyan]")

    def _dl(obj):
        rel_path = obj.object_name
        if MINIO_PREFIX:
            rel_path = obj.object_name[len(MINIO_PREFIX):].lstrip("/")
        dest = os.path.join(DATASET_DIR, rel_path)
        os.makedirs(Path(dest).parent, exist_ok=True)
        for attempt in range(3):
            try:
                client.fget_object(MINIO_BUCKET, obj.object_name, dest)
                return dest
            except Exception:
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
                else:
                    raise
        return dest

    t0 = time.time()
    downloaded = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(_dl, o): o for o in objects}
        for f in as_completed(futures):
            try:
                f.result()
                downloaded += 1
                if downloaded % 200 == 0:
                    print(f"  [cyan]Progress: {downloaded}/{len(objects)}[/cyan]")
            except Exception as exc:
                print(f"[red]Failed: {futures[f].object_name}: {exc}[/red]")

    duration = round(time.time() - t0, 2)
    print(f"[green]Downloaded {downloaded}/{len(objects)} in {duration}s[/green]")
    return DATASET_DIR


def fix_data_yaml(dataset_dir: str) -> str:
    """Fix data.yaml to use absolute paths."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    # Set absolute paths
    cfg["path"] = os.path.abspath(dataset_dir)
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images"
    cfg["test"] = "test/images"

    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    print(f"[green]Fixed data.yaml:[/green]")
    print(f"  path: {cfg['path']}")
    print(f"  train: {cfg['train']}")
    print(f"  val: {cfg['val']}")
    print(f"  test: {cfg['test']}")
    print(f"  names: {cfg['names']}")
    return yaml_path


# ---------------------------------------------------------------------------
# Prediction visualization
# ---------------------------------------------------------------------------
def predict_and_log(model: YOLO, data_yaml: str, task):
    """Run predictions on test set and log to ClearML."""
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)

    test_dir = os.path.join(cfg["path"], cfg.get("test", cfg["val"]))
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = [
        os.path.join(test_dir, f)
        for f in os.listdir(test_dir)
        if Path(f).suffix.lower() in image_exts
    ][:40]

    if not image_paths:
        print("[yellow]No test images found for prediction.[/yellow]")
        return

    print(f"[cyan]Running predictions on {len(image_paths)} test images[/cyan]")
    results = model.predict(
        source=image_paths,
        imgsz=IMGSZ,
        conf=0.25,
        device=DEVICE,
        verbose=False,
    )
    results = list(results)

    # Save grids and log to ClearML
    logger = task.get_logger() if task else None
    grids_dir = os.path.join(os.getcwd(), "results-training", "grids")
    os.makedirs(grids_dir, exist_ok=True)

    images_group = []
    grid_idx = 0
    for i, r in enumerate(results):
        im_bgr = r.plot(conf=True, labels=True, boxes=True)
        im_rgb = im_bgr[..., ::-1]
        images_group.append(im_rgb)

        if len(images_group) == 4 or (
            i == len(results) - 1 and images_group
        ):
            max_h = max(img.shape[0] for img in images_group)
            max_w = max(img.shape[1] for img in images_group)
            padded = []
            for img in images_group:
                h, w = img.shape[:2]
                p = np.pad(
                    img,
                    ((0, max_h - h), (0, max_w - w), (0, 0)),
                    mode="constant",
                )
                padded.append(p)
            while len(padded) < 4:
                padded.append(np.zeros((max_h, max_w, 3), dtype=np.uint8))
            top = np.concatenate(padded[:2], axis=1)
            bottom = np.concatenate(padded[2:], axis=1)
            grid = np.concatenate([top, bottom], axis=0)

            # Save locally
            cv2.imwrite(
                os.path.join(grids_dir, f"grid_{grid_idx:03d}.jpg"),
                grid[..., ::-1],
            )

            # Log to ClearML
            if logger:
                logger.report_image(
                    title="Test Predictions",
                    series=f"grid-{grid_idx}",
                    iteration=0,
                    image=grid,
                )
            grid_idx += 1
            images_group = []

    print(f"[green]Saved {grid_idx} prediction grids[/green]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(
        "[bold magenta]"
        "=== Chess Board YOLO Training Pipeline ==="
        "[/bold magenta]"
    )
    print(f"  Model: {YOLO_MODEL}")
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: {EPOCHS}, Batch: {BATCH}, ImgSz: {IMGSZ}")

    # 1. Init ClearML
    print("\n[bold]1. Initializing ClearML...[/bold]")
    task = None
    try:
        from clearml import Task

        task = Task.init(
            project_name=CLEARML_PROJECT,
            task_name=CLEARML_TASK_NAME,
            reuse_last_task_id=False,
        )
        task.connect(
            {
                "model": YOLO_MODEL,
                "epochs": EPOCHS,
                "batch": BATCH,
                "imgsz": IMGSZ,
                "device": DEVICE,
                "dataset": f"s3://{MINIO_BUCKET}/{MINIO_PREFIX}",
            },
            name="Training Config",
        )
        task.add_tags(["chess-board", "yolo26n", f"ep{EPOCHS}"])
        print(f"[green]ClearML task: {task.id}[/green]")
    except Exception as e:
        print(f"[yellow]ClearML unavailable: {e}[/yellow]")

    # 2. Download dataset
    print("\n[bold]2. Downloading dataset from MinIO...[/bold]")
    dataset_dir = download_dataset_from_minio()

    # 3. Fix data.yaml paths
    print("\n[bold]3. Preparing data.yaml...[/bold]")
    data_yaml = fix_data_yaml(dataset_dir)

    # 4. Train
    print(f"\n[bold]4. Training YOLO ({YOLO_MODEL})...[/bold]")
    model = YOLO(YOLO_MODEL)

    train_results = model.train(
        data=data_yaml,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        device=DEVICE,
        workers=WORKERS,
        project="runs-chess",
        name="train",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        val=True,
        plots=True,
        save=True,
        amp=False,  # No AMP on CPU
    )

    print("[green]Training complete![/green]")

    # 5. Validate on test set
    print("\n[bold]5. Validating on test set...[/bold]")
    try:
        val_results = model.val(
            data=data_yaml,
            split="test",
            batch=BATCH,
            imgsz=IMGSZ,
            device=DEVICE,
            plots=True,
        )
        print(f"[green]Test mAP50: {val_results.box.map50:.4f}[/green]")
        print(f"[green]Test mAP50-95: {val_results.box.map:.4f}[/green]")
    except Exception as e:
        print(f"[red]Validation error: {e}[/red]")

    # 6. Predictions
    print("\n[bold]6. Running test predictions...[/bold]")
    best_model = YOLO(model.trainer.best)
    predict_and_log(best_model, data_yaml, task)

    # 7. Summary
    print("\n[bold green]=== Training Complete ===[/bold green]")
    print(f"  Best model: {model.trainer.best}")
    if task:
        print(
            f"  ClearML: https://clearml.multiagent.vision"
            f"/projects/*/experiments/{task.id}"
        )
        task.close()

    print(f"  Results: {os.path.abspath('runs-chess/train')}")


if __name__ == "__main__":
    main()
