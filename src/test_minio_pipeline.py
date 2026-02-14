"""Test pipeline: MinIO -> YOLO analysis -> ClearML logging (optional).

This script connects to MinIO, downloads images from a YOLO-format dataset,
runs YOLO26 inference (pretrained), and logs results to ClearML
(if available) or saves them locally.

Usage:
    # Set env vars (or create .env from .env.example)
    PYTHONPATH=. uv run src/test_minio_pipeline.py

Environment variables required:
    MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY,
    MINIO_BUCKET_NAME, MINIO_PREFIX (optional)

ClearML env vars (optional):
    CLEARML_API_HOST, CLEARML_WEB_HOST, CLEARML_FILES_HOST,
    CLEARML_API_ACCESS_KEY, CLEARML_API_SECRET_KEY
"""

import os
import shutil
import sys
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Cloudflare Access: patch requests.Session so ClearML SDK sends CF headers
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

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "play.min.io:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "")
MINIO_BUCKET = os.getenv("MINIO_BUCKET_NAME", "my-bucket")
MINIO_PREFIX = os.getenv("MINIO_PREFIX", "")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"
MINIO_REGION = os.getenv("MINIO_REGION", "")

# ClearML project settings
CLEARML_PROJECT = "Test/MinIO-YOLO-Pipeline"
CLEARML_TASK_NAME = "test-minio-yolo-analysis"

# YOLO model (pretrained, downloads automatically)
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo26n.pt")

# Local directories
DOWNLOAD_DIR = "./tmp-minio-test"
RESULTS_DIR = "./results-minio-test"

# Image extensions to look for in MinIO
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Max images to download / analyze
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "50"))


# ---------------------------------------------------------------------------
# MinIO helpers
# ---------------------------------------------------------------------------
def create_minio_client() -> Minio:
    """Create and validate MinIO client."""
    if not all([MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY]):
        print(
            "[bold red]Missing MinIO credentials.[/bold red]\n"
            "Set MINIO_ENDPOINT, MINIO_ACCESS_KEY, MINIO_SECRET_KEY"
        )
        sys.exit(1)

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
        region=MINIO_REGION or None,
    )

    # Quick connectivity check
    if not client.bucket_exists(MINIO_BUCKET):
        print(f"[bold red]Bucket '{MINIO_BUCKET}' not found.[/bold red]")
        sys.exit(1)

    print(f"[bold green]Connected to MinIO[/bold green] {MINIO_ENDPOINT}")
    print(f"  bucket: {MINIO_BUCKET}, prefix: '{MINIO_PREFIX}'")
    return client


def _download_one_with_retry(
    client: Minio, bucket: str, obj, output_dir: str, prefix: str,
    max_retries: int = 3,
) -> str:
    """Download a single object with retries."""
    rel_path = obj.object_name
    if prefix:
        rel_path = obj.object_name[len(prefix) :].lstrip("/")
    dest = os.path.join(output_dir, rel_path)
    os.makedirs(Path(dest).parent, exist_ok=True)

    for attempt in range(max_retries):
        try:
            client.fget_object(bucket, obj.object_name, dest)
            return dest
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))
            else:
                raise
    return dest


def download_dataset(client: Minio, output_dir: str) -> str:
    """Download entire YOLO-format dataset from MinIO, preserving structure.

    Uses low concurrency (2 workers) to avoid AccessDenied from rate
    limiting on the S3/MinIO proxy, with per-file retries.

    Returns path to the local dataset root.
    """
    os.makedirs(output_dir, exist_ok=True)

    objects = list(
        client.list_objects(MINIO_BUCKET, prefix=MINIO_PREFIX, recursive=True)
    )
    print(f"[cyan]Found {len(objects)} objects in MinIO[/cyan]")

    t0 = time.time()
    downloaded = 0
    failed = 0

    # Low concurrency to avoid S3 proxy rate-limiting
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(
                _download_one_with_retry,
                client, MINIO_BUCKET, o, output_dir, MINIO_PREFIX,
            ): o
            for o in objects
        }
        for future in as_completed(futures):
            try:
                future.result()
                downloaded += 1
                if downloaded % 100 == 0:
                    print(
                        f"  [cyan]Progress: {downloaded}/{len(objects)}[/cyan]"
                    )
            except Exception as exc:
                failed += 1
                key = futures[future].object_name
                print(f"[red]Failed: {key}: {exc}[/red]")

    duration = round(time.time() - t0, 2)
    print(
        f"[green]Downloaded {downloaded} files in {duration}s"
        f" ({failed} failed)[/green]"
    )
    return output_dir


def list_images_local(directory: str) -> list[str]:
    """Recursively find all image files in a local directory."""
    image_paths = []
    for root, _, files in os.walk(directory):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(os.path.join(root, f))
    return sorted(image_paths)


# ---------------------------------------------------------------------------
# YOLO inference
# ---------------------------------------------------------------------------
def run_yolo_inference(model: YOLO, image_paths: list[str]) -> list:
    """Run YOLO inference on images and return results."""
    import torch

    print(f"[cyan]Running YOLO inference on {len(image_paths)} images...[/cyan]")
    device = "0" if torch.cuda.is_available() else "cpu"
    results = model.predict(
        source=image_paths,
        imgsz=640,
        conf=0.25,
        iou=0.7,
        device=device,
        stream=False,
        verbose=False,
    )
    return list(results)


# ---------------------------------------------------------------------------
# Results: local saving + optional ClearML logging
# ---------------------------------------------------------------------------
def collect_stats(results: list) -> dict:
    """Collect aggregate detection statistics from results."""
    total_detections = 0
    all_confidences = []
    class_counts: dict[str, int] = {}

    for r in results:
        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            total_detections += len(boxes)
            confs = boxes.conf.cpu().numpy().tolist()
            all_confidences.extend(confs)
            names = r.names or {}
            for cls_id in boxes.cls.cpu().numpy().astype(int).tolist():
                cls_name = names.get(cls_id, str(cls_id))
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

    mean_conf = float(np.mean(all_confidences)) if all_confidences else 0.0

    return {
        "total_images": len(results),
        "total_detections": total_detections,
        "mean_confidence": round(mean_conf, 4),
        "class_counts": class_counts,
        "all_confidences": all_confidences,
    }


def save_results_local(results: list, stats: dict, output_dir: str):
    """Save prediction images and summary locally."""
    os.makedirs(output_dir, exist_ok=True)

    # Save annotated images
    img_dir = os.path.join(output_dir, "predictions")
    os.makedirs(img_dir, exist_ok=True)

    for i, r in enumerate(results):
        im_bgr = r.plot(conf=True, labels=True, boxes=True, masks=True)
        out_path = os.path.join(img_dir, f"pred_{i:04d}.jpg")
        cv2.imwrite(out_path, im_bgr)

    # Save 2x2 grids
    grids_dir = os.path.join(output_dir, "grids")
    os.makedirs(grids_dir, exist_ok=True)

    images_group = []
    grid_idx = 0
    for i, r in enumerate(results):
        im_bgr = r.plot(conf=True, labels=True, boxes=True, masks=True)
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
            grid_bgr = grid[..., ::-1]
            cv2.imwrite(
                os.path.join(grids_dir, f"grid_{grid_idx:03d}.jpg"), grid_bgr
            )
            grid_idx += 1
            images_group = []

    # Save summary
    summary = {
        "total_images": stats["total_images"],
        "total_detections": stats["total_detections"],
        "mean_confidence": stats["mean_confidence"],
        "class_counts": stats["class_counts"],
    }
    summary_path = os.path.join(output_dir, "summary.yaml")
    with open(summary_path, "w") as f:
        yaml.dump(summary, f, default_flow_style=False)

    print(f"[green]Saved {len(results)} annotated images to {img_dir}[/green]")
    print(f"[green]Saved {grid_idx} grids to {grids_dir}[/green]")
    print(f"[green]Summary saved to {summary_path}[/green]")


def log_results_to_clearml(task, results, stats):
    """Log inference results to ClearML: images, metrics, summary."""
    logger = task.get_logger()

    # --- Per-image predictions as image grids (2x2) ---
    images_group = []
    for i, r in enumerate(results):
        im_bgr = r.plot(conf=True, labels=True, boxes=True, masks=True)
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
            logger.report_image(
                title="Predictions",
                series=f"grid-{i // 4}",
                iteration=0,
                image=grid,
            )
            images_group = []

    # Scalars
    logger.report_single_value(
        name="Total Images", value=stats["total_images"]
    )
    logger.report_single_value(
        name="Total Detections", value=stats["total_detections"]
    )
    if stats["mean_confidence"] > 0:
        logger.report_single_value(
            name="Mean Confidence", value=stats["mean_confidence"]
        )

    # Class distribution
    for cls_name, count in stats["class_counts"].items():
        logger.report_scalar(
            title="Class Distribution",
            series=cls_name,
            value=count,
            iteration=0,
        )

    # Confidence histogram
    if stats["all_confidences"]:
        logger.report_histogram(
            title="Confidence Distribution",
            series="All Detections",
            values=stats["all_confidences"],
            iteration=0,
            xaxis="Confidence",
            yaxis="Count",
        )

    print(
        f"[green]Logged to ClearML: "
        f"{stats['total_images']} images, "
        f"{stats['total_detections']} detections, "
        f"{len(stats['class_counts'])} classes[/green]"
    )


def try_init_clearml():
    """Try to initialize ClearML. Returns task or None if unavailable."""
    try:
        from clearml import Task

        task = Task.init(
            project_name=CLEARML_PROJECT,
            task_name=CLEARML_TASK_NAME,
            reuse_last_task_id=False,
        )
        # Log MinIO config (no secrets)
        task.connect(
            {
                "minio_endpoint": MINIO_ENDPOINT,
                "minio_bucket": MINIO_BUCKET,
                "minio_prefix": MINIO_PREFIX,
                "minio_secure": MINIO_SECURE,
                "yolo_model": YOLO_MODEL,
                "max_images": MAX_IMAGES,
            },
            name="Pipeline Config",
        )
        print("[bold green]ClearML initialized[/bold green]")
        return task
    except Exception as e:
        print(
            f"[yellow]ClearML not available ({e}). "
            f"Results will be saved locally only.[/yellow]"
        )
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(
        "[bold magenta]"
        "===  MinIO -> YOLO -> ClearML Test Pipeline  ==="
        "[/bold magenta]"
    )

    # 1. Try ClearML (optional)
    print("\n[bold]1. Checking ClearML...[/bold]")
    task = try_init_clearml()

    # 2. Connect to MinIO and download dataset
    print("\n[bold]2. Connecting to MinIO...[/bold]")
    minio_client = create_minio_client()

    print("\n[bold]3. Downloading dataset from MinIO...[/bold]")
    if os.path.exists(DOWNLOAD_DIR):
        shutil.rmtree(DOWNLOAD_DIR)
    dataset_dir = download_dataset(minio_client, DOWNLOAD_DIR)

    # Check for data.yaml (YOLO format dataset)
    data_yaml = os.path.join(dataset_dir, "data.yaml")
    if os.path.exists(data_yaml):
        with open(data_yaml) as f:
            data_cfg = yaml.safe_load(f)
        print(f"[green]Found data.yaml:[/green] {data_cfg}")

    # Find images to analyze
    test_dir = os.path.join(dataset_dir, "test", "images")
    if not os.path.isdir(test_dir):
        test_dir = os.path.join(dataset_dir, "valid", "images")
    if not os.path.isdir(test_dir):
        test_dir = dataset_dir

    image_paths = list_images_local(test_dir)[:MAX_IMAGES]
    print(f"[cyan]Selected {len(image_paths)} images for analysis[/cyan]")

    if not image_paths:
        print("[bold red]No images found. Exiting.[/bold red]")
        if task:
            task.close()
        return

    # 4. Load YOLO model and run inference
    print(f"\n[bold]4. Loading YOLO model ({YOLO_MODEL})...[/bold]")
    model = YOLO(YOLO_MODEL)

    results = run_yolo_inference(model, image_paths)
    stats = collect_stats(results)

    print(
        f"\n[bold cyan]Results:[/bold cyan] "
        f"{stats['total_images']} images, "
        f"{stats['total_detections']} detections, "
        f"mean conf: {stats['mean_confidence']}"
    )
    print(f"  Classes: {stats['class_counts']}")

    # 5. Save results locally (always)
    print(f"\n[bold]5. Saving results locally to {RESULTS_DIR}...[/bold]")
    if os.path.exists(RESULTS_DIR):
        shutil.rmtree(RESULTS_DIR)
    save_results_local(results, stats, RESULTS_DIR)

    # 6. Log to ClearML (if available)
    if task:
        print("\n[bold]6. Logging to ClearML...[/bold]")
        log_results_to_clearml(task, results, stats)
        task.close()
        print(
            f"  View: {os.getenv('CLEARML_WEB_HOST', 'https://clearml.multiagent.vision')}"
        )
    else:
        print("\n[bold]6. ClearML skipped (not available)[/bold]")

    # 7. Cleanup downloaded dataset
    print("\n[bold]7. Cleanup...[/bold]")
    shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)

    print("\n[bold green]Pipeline complete![/bold green]")
    print(f"  Results saved to: {os.path.abspath(RESULTS_DIR)}")


if __name__ == "__main__":
    main()
