"""FastAPI web application for sign language video training."""

import contextvars
import csv
import json
import os
import re
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

import torch
import mediapipe as mp
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import metrics
from src.train.modeling import LSTMClassifier
from src.train.preprocess_pipeline import (
    center_and_scale,
    extract_face_subset,
    hand_present_mask
)

app = FastAPI(title="sudo-visign Web App")

# Cluster sets ENABLE_WEB_UI=false so the process does not create directories on a read-only root.
ENABLE_WEB_UI = os.environ.get("ENABLE_WEB_UI", "true").lower() == "true"
CHECKPOINT_PATH = Path(os.environ.get("CHECKPOINT_PATH", "artifacts/lstm_150.pt"))
LABEL_MAPPING_PATH = Path(os.environ.get("LABEL_MAPPING_PATH", "label_mapping.json"))
TARGET_FRAMES = int(os.environ.get("TARGET_FRAMES", "150"))
MIN_FRAMES = int(os.environ.get("MIN_FRAMES", "10"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "600"))
MAX_VIDEO_BYTES = int(os.environ.get("MAX_VIDEO_BYTES", str(20 * 1024 * 1024)))
TOP_K = int(os.environ.get("TOP_K", "5"))
# Percent, same variable and default as the web route that grades the learner.
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "50"))

# Milliseconds per stage for the current request. Values only, never payloads.
request_stages: contextvars.ContextVar[Dict[str, float]] = contextvars.ContextVar("request_stages")


def sign_key(text: str) -> str:
    """Match lesson text such as "là gì?" with the file-safe model label "là gì_"."""
    return " ".join(re.sub(r"[\W_]+", " ", unicodedata.normalize("NFC", text).lower()).split())


def note_stage(name: str, started: float) -> None:
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    try:
        request_stages.get()[name] = elapsed
    except LookupError:
        pass


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Log request metadata only. Never log the body, video, or keypoints."""
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    stages: Dict[str, float] = {}
    token = request_stages.set(stages)
    started = time.perf_counter()
    status_code = 500
    error_type = "-"
    # Probes and scrapes would drown out real traffic in the dashboard.
    tracked = request.url.path not in ("/metrics", "/healthz", "/readyz")
    if tracked:
        metrics.HTTP_IN_FLIGHT.inc()
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception as exc:
        error_type = type(exc).__name__
        raise
    finally:
        elapsed = time.perf_counter() - started
        if tracked:
            metrics.HTTP_IN_FLIGHT.dec()
            route = getattr(request.scope.get("route"), "path", "unmatched")
            metrics.record_request(route, status_code, elapsed, stages)
        duration_ms = round(elapsed * 1000, 1)
        version = "-" if model_bundle is None else model_bundle.get("model_version", "-")
        stage_fields = " ".join(f"{key}={value}" for key, value in stages.items())
        print(
            f"request_id={request_id} method={request.method} path={request.url.path} "
            f"status={status_code} duration_ms={duration_ms} model_version={version} "
            f"error_type={error_type} {stage_fields}".rstrip()
        )
        request_stages.reset(token)
    response.headers["x-request-id"] = request_id
    return response


@app.exception_handler(StarletteHTTPException)
async def count_rejected(request: Request, exc: StarletteHTTPException):
    if exc.status_code in (413, 422):
        metrics.INPUT_REJECTED.labels(reason=str(exc.detail)).inc()
    return await http_exception_handler(request, exc)


@app.exception_handler(RequestValidationError)
async def count_invalid(request: Request, exc: RequestValidationError):
    metrics.INPUT_REJECTED.labels(reason="invalid_request").inc()
    return await request_validation_exception_handler(request, exc)

if ENABLE_WEB_UI:
    static_dir = Path("static")
    static_dir.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    templates_dir = Path("templates")
    templates_dir.mkdir(exist_ok=True)
    templates = Jinja2Templates(directory=str(templates_dir))
else:
    templates = None

# Constants
POSE_LEN = 25
HAND_LEN = 21
FACE_LEN = 468
UPPER_BODY_INDEXES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 15, 17, 19, 21,
    12, 14, 16, 18, 20, 22,
    23, 24
]

# Global model bundle
model_bundle = None
# Cache MediaPipe holistic instance for reuse
_holistic_cache = None


def load_model_bundle(checkpoint_path: Path, json_path: Optional[Path] = None):
    """
    Load model from checkpoint with optional JSON label mapping.
    
    Args:
        checkpoint_path: Path to model checkpoint (.pt or .pth)
        json_path: Optional path to label_mapping.json (for validation/fallback)
    """
    global model_bundle
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("model_config", {})
    label2idx = checkpoint.get("label2idx", {})
    
    # Nếu checkpoint không có label2idx, thử load từ JSON
    if not label2idx and json_path and json_path.exists():
        print(f"Warning: Checkpoint không có label2idx, đang load từ JSON: {json_path}")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                label2idx = json.load(f)
            print(f"Loaded {len(label2idx)} labels from JSON")
        except Exception as e:
            print(f"Error loading JSON: {e}")
            raise ValueError("Không thể load label2idx từ checkpoint hoặc JSON")
    elif not label2idx:
        raise ValueError("Checkpoint không chứa label2idx và không có JSON fallback")
    
    # Validate với JSON nếu có
    if json_path and json_path.exists():
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_label2idx = json.load(f)
            
            if json_label2idx != label2idx:
                print(f"Warning: JSON mapping khác với checkpoint!")
                print(f"  Checkpoint: {len(label2idx)} labels")
                print(f"  JSON: {len(json_label2idx)} labels")
                print(f"  → Sử dụng mapping từ checkpoint (chính xác hơn)")
            else:
                print(f"✓ JSON mapping khớp với checkpoint ({len(label2idx)} labels)")
        except Exception as e:
            print(f"Warning: Không thể validate với JSON: {e}")
    
    model = LSTMClassifier(
        in_feat=config.get("in_feat"),
        proj_dim=config.get("proj_dim", 256),
        hidden_size=config.get("hidden_size", 256),
        num_layers=config.get("num_layers", 2),
        bidirectional=config.get("bidirectional", True),
        dropout=config.get("dropout", 0.35),
        num_classes=config.get("num_classes", len(label2idx) or 1),
        use_attention=config.get("use_attention", True),
    )
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    idx_to_label = {idx: label for label, idx in label2idx.items()}
    input_dim = config.get("in_feat")
    
    # metadata.json is written next to the checkpoint by `registry export`.
    meta_path = checkpoint_path.parent / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    model_version = meta.get("model_version") or checkpoint_path.name
    dataset_version = meta.get("dataset_version") or "unknown"

    model_bundle = {
        "model": model,
        "idx_to_label": idx_to_label,
        "label2idx": label2idx,  # Lưu thêm để dùng cho API
        "sign_by_key": {sign_key(label): label for label in label2idx},
        "input_dim": input_dim,
        "device": device,
        "model_version": model_version,
        "dataset_version": dataset_version,
    }
    metrics.record_model(model_version, dataset_version, list(label2idx))
    
    print(f"Model loaded successfully. Device: {device}, Classes: {len(idx_to_label)}")


def landmark_to_array(landmark_list, expected_n: int) -> np.ndarray:
    """Convert MediaPipe landmarks to numpy array."""
    arr = np.zeros((expected_n, 3), dtype=np.float32)
    if not landmark_list:
        return arr
    for idx, landmark in enumerate(landmark_list):
        if idx >= expected_n:
            break
        arr[idx, 0] = landmark.x
        arr[idx, 1] = landmark.y
        arr[idx, 2] = landmark.z
    return arr


def resample_keypoints(sequence: List[Dict[str, np.ndarray]], target_frames: int = TARGET_FRAMES) -> List[Dict[str, np.ndarray]]:
    """Resample keypoint sequence to target number of frames."""
    num_frames = len(sequence)
    if num_frames == 0:
        raise ValueError("No frames captured for resampling.")
    if num_frames == target_frames:
        return sequence
    if num_frames == 1:
        single_frame = sequence[0]
        return [{k: v.copy() for k, v in single_frame.items()} for _ in range(target_frames)]
    
    old_idx = np.linspace(0.0, num_frames - 1, num_frames, dtype=np.float32)
    new_idx = np.linspace(0.0, num_frames - 1, target_frames, dtype=np.float32)
    
    keys = sequence[0].keys()
    stacked = {key: np.stack([frame[key] for frame in sequence], axis=0) for key in keys}
    resampled = {}
    
    for key, data in stacked.items():
        flat = data.reshape(num_frames, -1)
        interp = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
        for col in range(flat.shape[1]):
            interp[:, col] = np.interp(new_idx, old_idx, flat[:, col])
        resampled[key] = interp.reshape(target_frames, data.shape[1], data.shape[2])
    
    output = []
    for t in range(target_frames):
        output.append({key: resampled[key][t].astype(np.float32) for key in keys})
    return output


def build_feature_sequence(
    pose: np.ndarray,
    left_hand: np.ndarray,
    right_hand: np.ndarray,
    face: np.ndarray,
    add_velocity: bool = True,
) -> Dict[str, np.ndarray]:
    """Build feature sequence from keypoints."""
    lh_mask = hand_present_mask(left_hand)
    rh_mask = hand_present_mask(right_hand)
    
    pose_norm, lh_norm, rh_norm, face_norm = center_and_scale(pose, left_hand, right_hand, face)
    
    pose_feat = pose_norm.reshape(pose_norm.shape[0], -1)
    lh_feat = lh_norm.reshape(lh_norm.shape[0], -1)
    rh_feat = rh_norm.reshape(rh_norm.shape[0], -1)
    face_feat = extract_face_subset(face_norm, use_pca=False)
    
    feat = np.concatenate([pose_feat, lh_feat, rh_feat, face_feat], axis=-1)
    feat = np.concatenate([feat, lh_mask[:, None], rh_mask[:, None]], axis=-1)
    feat = np.clip(feat, -1.5, 1.5)
    
    if add_velocity:
        velocity = np.diff(feat, axis=0, prepend=feat[[0], :])
        feat = np.concatenate([feat, velocity], axis=-1)
    
    frame_mask = np.maximum(lh_mask, rh_mask).astype(np.float32)
    metrics.HAND_PRESENCE.observe(float(frame_mask.mean()))
    if frame_mask.sum() == 0:
        frame_mask[:] = 1.0
    
    return {"features": feat.astype(np.float32), "frame_mask": frame_mask}


def process_video(video_bytes: bytes, target_sign: str = "") -> Dict:
    """Process video and return predictions."""
    global model_bundle
    
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")
    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="video_too_large")
    
    import tempfile
    tmp_path = None
    try:
        started = time.perf_counter()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm", dir="/tmp") as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        note_stage("read_ms", started)

        started = time.perf_counter()
        cap = cv2.VideoCapture(tmp_path)
        note_stage("decode_open_ms", started)

        target_width = 640
        target_height = 360

        global _holistic_cache
        if _holistic_cache is None:
            _holistic_cache = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=0,
                enable_segmentation=False,
                refine_face_landmarks=False,
                smooth_landmarks=True,
            )
        holistic = _holistic_cache

        keypoint_buffer = []
        decode_s = 0.0
        mediapipe_s = 0.0

        while cap.isOpened():
            started = time.perf_counter()
            ret, frame = cap.read()
            decode_s += time.perf_counter() - started
            if not ret:
                break

            frame_resized = cv2.resize(frame, (target_width, target_height))
            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)

            started = time.perf_counter()
            results = holistic.process(frame_rgb)
            mediapipe_s += time.perf_counter() - started

            keypoint_buffer.append({
                "pose": landmark_to_array(
                    results.pose_landmarks.landmark if results.pose_landmarks else [],
                    expected_n=33,
                )[UPPER_BODY_INDEXES],
                "left_hand": landmark_to_array(
                    results.left_hand_landmarks.landmark if results.left_hand_landmarks else [],
                    HAND_LEN,
                ),
                "right_hand": landmark_to_array(
                    results.right_hand_landmarks.landmark if results.right_hand_landmarks else [],
                    HAND_LEN,
                ),
                "face": landmark_to_array(
                    results.face_landmarks.landmark if results.face_landmarks else [],
                    FACE_LEN,
                ),
            })
        cap.release()
        try:
            request_stages.get()["decode_ms"] = round(decode_s * 1000, 1)
            request_stages.get()["mediapipe_ms"] = round(mediapipe_s * 1000, 1)
        except LookupError:
            pass
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    if not keypoint_buffer:
        raise HTTPException(status_code=422, detail="no_frames")
    if len(keypoint_buffer) > MAX_FRAMES:
        raise HTTPException(status_code=422, detail="too_many_frames")

    started = time.perf_counter()
    resampled = resample_keypoints(keypoint_buffer, TARGET_FRAMES)
    pose = np.stack([frame["pose"] for frame in resampled], axis=0)
    left_hand = np.stack([frame["left_hand"] for frame in resampled], axis=0)
    right_hand = np.stack([frame["right_hand"] for frame in resampled], axis=0)
    face = np.stack([frame["face"] for frame in resampled], axis=0)
    seq = build_feature_sequence(pose, left_hand, right_hand, face, add_velocity=True)
    features = seq["features"]
    frame_mask = seq["frame_mask"]
    note_stage("preprocess_ms", started)

    if features.shape[1] != model_bundle["input_dim"]:
        raise HTTPException(status_code=422, detail="feature_dimension_mismatch")

    started = time.perf_counter()
    inputs = torch.from_numpy(features).unsqueeze(0).to(model_bundle["device"])
    mask = torch.from_numpy(frame_mask).unsqueeze(0).to(model_bundle["device"])
    with torch.inference_mode():
        logits, _ = model_bundle["model"](inputs, mask)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    note_stage("infer_ms", started)

    started = time.perf_counter()
    top_indices = probs.argsort()[::-1][:TOP_K]
    predictions = []
    for idx in top_indices:
        label = model_bundle["idx_to_label"].get(int(idx), str(idx))
        predictions.append({"label": label, "probability": float(probs[idx] * 100.0)})
    note_stage("serialize_ms", started)
    confidence = float(probs[top_indices[0]])
    metrics.record_prediction(predictions[0]["label"], confidence)
    sign = model_bundle["sign_by_key"].get(sign_key(target_sign))
    if sign is not None:
        metrics.record_attempt(sign, predictions[0]["label"], confidence, MIN_CONFIDENCE / 100)

    return {"predictions": predictions, "model_version": model_bundle.get("model_version")}


def load_video_data() -> List[Dict[str, str]]:
    """Load video data from CSV file."""
    csv_path = Path("data/cleaned_data.csv")
    videos = []
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            videos.append({
                "id": row["ID"],
                "topic": row["TOPIC"],
                "label": row["LABEL"],
                "video_url": row["VIDEO_URL"]
            })
    
    return videos


def extract_vimeo_id(video_url: str) -> str:
    """Extract Vimeo video ID from URL."""
    if "/video/" in video_url:
        video_id = video_url.split("/video/")[1].split("?")[0]
        return video_id
    return ""


@app.on_event("startup")
async def startup_event():
    """Load the pinned checkpoint. /readyz stays 503 until this succeeds."""
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    if not CHECKPOINT_PATH.exists():
        print(f"Warning: checkpoint not found at {CHECKPOINT_PATH}. Predictions stay unavailable.")
        return

    json_path = LABEL_MAPPING_PATH if LABEL_MAPPING_PATH.exists() else None
    try:
        load_model_bundle(CHECKPOINT_PATH, json_path)
        print(f"Model loaded from {CHECKPOINT_PATH}")
    except Exception as exc:
        print(f"Error: could not load model: {type(exc).__name__}")


@app.get("/healthz")
async def healthz():
    """Process is up. Does not check whether the checkpoint is loaded."""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz():
    """Ready only after the checkpoint is loaded. Kubernetes uses this before sending traffic."""
    if model_bundle is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "model_not_loaded"},
        )
    return {
        "status": "ready",
        "model_version": model_bundle.get("model_version"),
    }


@app.get("/metadata")
async def metadata():
    """Serving identity for smoke tests. Does not include weights or payloads."""
    if model_bundle is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "model_not_loaded"},
        )
    return {
        "model_version": model_bundle.get("model_version"),
        "dataset_version": model_bundle.get("dataset_version"),
        "checkpoint": str(CHECKPOINT_PATH),
        "num_classes": len(model_bundle.get("label2idx") or {}),
        "in_feat": model_bundle.get("input_dim"),
    }


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Main page. Disabled in the cluster so the image does not need the dataset browser."""
    if not ENABLE_WEB_UI or templates is None:
        return JSONResponse({"service": "visign-model", "ui": False})
    videos = load_video_data()
    
    # Get unique topics
    topics = sorted(set(v["topic"] for v in videos))
    
    # Extract Vimeo IDs
    for video in videos:
        video["vimeo_id"] = extract_vimeo_id(video["video_url"])
    
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "videos": videos,
            "topics": topics
        }
    )


@app.post("/api/predict")
async def predict_video(file: UploadFile = File(...), target_sign: str = Form("")):
    """Predict sign language from uploaded video."""
    started = time.perf_counter()
    video_bytes = await file.read()
    note_stage("upload_ms", started)
    try:
        result = process_video(video_bytes, target_sign)
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"predict_failed error_type={type(exc).__name__}")
        raise HTTPException(status_code=500, detail="prediction_failed")


class KeypointsRequest(BaseModel):
    keypoints: List[Dict[str, List]]


@app.post("/api/predict-keypoints")
async def predict_keypoints(keypoints_data: KeypointsRequest):
    """Predict sign language from keypoints array (real-time, much faster)."""
    global model_bundle
    
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="model_not_loaded")
    
    try:
        keypoint_buffer_raw = keypoints_data.keypoints
        
        if not keypoint_buffer_raw or len(keypoint_buffer_raw) < MIN_FRAMES:
            raise HTTPException(status_code=422, detail="too_few_frames")
        
        # Convert JSON format to numpy arrays
        keypoint_buffer = []
        for kp_frame in keypoint_buffer_raw:
            # An empty part means "not detected" and becomes zeros. Any other shape is a client error.
            def to_array(data, expected_len):
                if not data:
                    return np.zeros((expected_len, 3), dtype=np.float32)
                try:
                    arr = np.array(data, dtype=np.float32)
                except (TypeError, ValueError):
                    arr = None
                if arr is None or arr.shape != (expected_len, 3):
                    raise HTTPException(status_code=422, detail="keypoint_shape_mismatch")
                return arr
            
            kp = {
                "pose": to_array(kp_frame.get("pose", []), POSE_LEN),
                "left_hand": to_array(kp_frame.get("left_hand", []), HAND_LEN),
                "right_hand": to_array(kp_frame.get("right_hand", []), HAND_LEN),
                "face": to_array(kp_frame.get("face", []), FACE_LEN),
            }
            keypoint_buffer.append(kp)
        
        started = time.perf_counter()
        resampled = resample_keypoints(keypoint_buffer, TARGET_FRAMES)
        pose = np.stack([frame["pose"] for frame in resampled], axis=0)
        left_hand = np.stack([frame["left_hand"] for frame in resampled], axis=0)
        right_hand = np.stack([frame["right_hand"] for frame in resampled], axis=0)
        face = np.stack([frame["face"] for frame in resampled], axis=0)
        seq = build_feature_sequence(pose, left_hand, right_hand, face, add_velocity=True)
        features = seq["features"]
        frame_mask = seq["frame_mask"]
        note_stage("preprocess_ms", started)
        
        if features.shape[1] != model_bundle["input_dim"]:
            raise HTTPException(status_code=422, detail="feature_dimension_mismatch")

        started = time.perf_counter()
        inputs = torch.from_numpy(features).unsqueeze(0).to(model_bundle["device"])
        mask = torch.from_numpy(frame_mask).unsqueeze(0).to(model_bundle["device"])
        
        with torch.inference_mode():
            logits, _ = model_bundle["model"](inputs, mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        note_stage("infer_ms", started)

        started = time.perf_counter()
        top_indices = probs.argsort()[::-1][:TOP_K]
        predictions = []
        for idx in top_indices:
            label = model_bundle["idx_to_label"].get(int(idx), str(idx))
            predictions.append({"label": label, "probability": float(probs[idx] * 100.0)})
        note_stage("serialize_ms", started)
        metrics.record_prediction(predictions[0]["label"], float(probs[top_indices[0]]))

        return JSONResponse(content={
            "predictions": predictions,
            "model_version": model_bundle.get("model_version"),
        })
    except HTTPException:
        raise
    except Exception as exc:
        print(f"predict_keypoints_failed error_type={type(exc).__name__}")
        raise HTTPException(status_code=500, detail="prediction_failed")


@app.get("/api/videos")
async def get_videos():
    """API endpoint to get all videos."""
    if not ENABLE_WEB_UI:
        raise HTTPException(status_code=404, detail="web_ui_disabled")
    videos = load_video_data()
    for video in videos:
        video["vimeo_id"] = extract_vimeo_id(video["video_url"])
    return {"videos": videos}


@app.get("/api/topics")
async def get_topics():
    """API endpoint to get all topics."""
    if not ENABLE_WEB_UI:
        raise HTTPException(status_code=404, detail="web_ui_disabled")
    videos = load_video_data()
    topics = sorted(set(v["topic"] for v in videos))
    return {"topics": topics}


@app.get("/api/labels")
async def get_labels():
    """API endpoint to get all available labels from model."""
    global model_bundle
    
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    idx_to_label = model_bundle.get("idx_to_label", {})
    # Trả về danh sách labels sắp xếp theo index
    labels = [{"index": idx, "label": label} for idx, label in sorted(idx_to_label.items())]
    
    return {
        "total": len(labels),
        "labels": labels
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
