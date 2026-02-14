# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Chess AI: A multi-service ML architecture for chess board analysis. Currently implements board detection using Ultralytics YOLO26 with MinIO dataset storage and ClearML integration (clearml.multiagent.vision). ClearML project: "Chess AI/boards". Designed as independent microservices with a shared utility layer.

## Commands Python
always using uv not python to running python
```
PYTHONPATH=. uv run {path}.py
```


## Common Commands

```bash
# Run board detector training locally
make run                    # PYTHONPATH=. uv run src/train.py

# Run board detector training via service entry point
PYTHONPATH=. uv run services/board_detector/train.py

# Run board detector inference server
PYTHONPATH=. uv run -m uvicorn services.board_detector.inference:app --port 8001

# Run all services via Docker Compose
docker compose up --build

# Run tests
make test_code              # pytest tests -v

# Linting and formatting (via pre-commit or directly)
uv run ruff check --fix     # Lint with auto-fix
uv run ruff format          # Format code

# Docker (single image)
make build-v2               # Build Python 3.12 image
make run-docker-v2          # Run in Docker with GPU

# Export requirements
make get-req                # Generate requirements.txt from uv
```

## Architecture

### Multi-Service Structure

```
chess-ai/
├── services/
│   ├── board_detector/        # YOLO26 board detection (implemented)
│   │   ├── train.py           # Training entry point (wraps src/train.py)
│   │   ├── inference.py       # FastAPI service (POST /predict_batch)
│   │   ├── model.py           # Model loading & prediction utilities
│   │   └── Dockerfile
│   ├── corner_detector/       # Board corner detection (placeholder)
│   │   ├── train.py / inference.py / model.py / Dockerfile
│   └── piece_recognizer/      # Chess piece classification (placeholder)
│       ├── train.py / inference.py / model.py / Dockerfile
├── shared/
│   ├── utils.py               # Image preprocessing, base64, logging
│   └── config.py              # Centralized env-based configuration
├── src/                       # Core training library
│   ├── train.py               # Main training pipeline
│   ├── params.py              # Default training parameters
│   ├── config.py              # Legacy env config
│   ├── data/                  # Data pipeline
│   ├── yolov8/                # Callbacks, exporter, metrics
│   ├── schema/                # Pydantic validation models
│   └── utils/                 # ClearML settings, model registration
├── docker-compose.yml         # 3 services on ports 8001/8002/8003
└── pyproject.toml
```

### Service Ports

| Service           | Port | Status      |
|-------------------|------|-------------|
| board_detector    | 8001 | Implemented |
| corner_detector   | 8002 | Placeholder |
| piece_recognizer  | 8003 | Placeholder |

### Training Pipeline Flow (src/train.py)

```
1. init_clearml()           → Create/connect ClearML task
2. config_clearml()         → Connect parameters from UI
3. DataHandler.export()     → Download & convert datasets
4. YOLO.train()             → Train with custom callbacks
5. YOLO.val()               → Validate model
6. export_handler()         → Export to multiple formats (ONNX, TensorRT, etc.)
7. _predicting_result()     → Run predictions & log grids to ClearML
```

### Data Flow

```
MinIO (YOLO or COCO format)
    ↓
MinioDatasetDownloader (src/data/downloader/method/minio_dir.py)
    ↓
[If COCO] Coco2Yolo Converter (src/data/converter/)
[If YOLO] Direct use with data.yaml path fix
    ↓
Dataset Split & YAML (src/data/setup.py)
    ↓
YOLO26 Training (board detection)
```

### Inference Flow (services/board_detector/inference.py)

```
POST /predict_batch (base64 images)
    ↓
decode_base64_image() (shared/utils.py)
    ↓
BoardDetectorModel.predict() (services/board_detector/model.py)
    ↓
JSON response with bounding boxes
```

### Key Directories

- **services/**: Microservice entry points (train, inference, model per service)
- **shared/**: Cross-service utilities (image utils, config, logging)
- **src/data/**: Data pipeline (downloaders, converters, dataset setup)
  - `downloader/method/`: CVAT, S3, MinIO implementations
  - `converter/coco2yolo.py`: COCO→YOLO format conversion
- **src/yolov8/**: YOLO-specific code (callbacks, exporter)
- **src/schema/**: Pydantic models for parameter validation
- **src/utils/**: ClearML settings, model registration helpers

### Configuration

- **shared/config.py**: Centralized environment configuration for all services
- **src/params.py**: Default parameters for training pipeline stages
- **src/config.py**: Legacy environment variables (MinIO, CVAT credentials)
- Parameters can be overridden in ClearML UI after first run

## Code Style

- Python 3.12 required
- Line length: 90 characters
- Double quotes for strings
- Ruff for linting/formatting with rules: E, F, I, UP, B, W, C90, N, D, PYI, PT, RET, SIM, ARG, ERA
- Pre-commit hooks configured
- Imports use absolute project structure (e.g., `from shared.utils import ...`)

## ClearML Integration Points

- **src/utils/clearml_settings.py**: Task initialization and parameter connection
- **src/yolov8/callbacks.py**: Custom training callbacks for metric logging, debug samples, model registration
- **src/utils/register_model.py**: Model registration with metadata
