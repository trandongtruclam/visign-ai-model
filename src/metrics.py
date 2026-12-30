"""Prometheus metrics for the inference service. Names match deploy/monitoring."""

from prometheus_client import Counter, Gauge, Histogram, Summary, disable_created_metrics

disable_created_metrics()

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20)
RATIO_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

HTTP_REQUESTS = Counter("visign_http_requests", "HTTP requests", ["route", "status"])
HTTP_DURATION = Histogram(
    "visign_http_request_duration_seconds", "HTTP request latency", ["route"], buckets=LATENCY_BUCKETS
)
HTTP_IN_FLIGHT = Gauge("visign_http_in_flight_requests", "Requests being processed")
STAGE_DURATION = Histogram(
    "visign_inference_stage_seconds", "Latency of each inference stage", ["stage"], buckets=LATENCY_BUCKETS
)
INPUT_REJECTED = Counter("visign_input_rejected", "Rejected inputs", ["reason"])
MODEL_LOADED = Gauge("visign_model_loaded", "1 when a checkpoint is loaded")
MODEL_INFO = Gauge("visign_model_info", "Serving model identity", ["model_version", "dataset_version"])
PREDICTIONS = Counter("visign_predictions", "Top-1 predictions", ["label"])
CONFIDENCE = Histogram("visign_prediction_confidence", "Top-1 confidence in [0, 1]", buckets=RATIO_BUCKETS)
HAND_PRESENCE = Histogram(
    "visign_input_hand_presence_ratio", "Share of frames with a detected hand", buckets=RATIO_BUCKETS
)
# "sign" is always a label the model knows, so the series count stays bounded.
SIGN_ATTEMPTS = Counter("visign_sign_attempts", "Practice attempts per target sign", ["sign", "outcome"])
SIGN_CONFIDENCE = Summary("visign_sign_confidence", "Top-1 confidence per target sign, in [0, 1]", ["sign"])

MODEL_LOADED.set(0)


def record_model(model_version: str, dataset_version: str, signs: list) -> None:
    MODEL_LOADED.set(1)
    MODEL_INFO.clear()
    MODEL_INFO.labels(model_version=model_version, dataset_version=dataset_version).set(1)
    # Start every series at 0, otherwise increase() misses the first attempt of a sign.
    for sign in signs:
        SIGN_CONFIDENCE.labels(sign=sign)
        for outcome in ("correct", "low_confidence", "wrong"):
            SIGN_ATTEMPTS.labels(sign=sign, outcome=outcome)


def record_prediction(label: str, confidence: float) -> None:
    PREDICTIONS.labels(label=label).inc()
    CONFIDENCE.observe(confidence)


def record_attempt(sign: str, predicted: str, confidence: float, min_confidence: float) -> None:
    if predicted != sign:
        outcome = "wrong"
    elif confidence < min_confidence:
        outcome = "low_confidence"
    else:
        outcome = "correct"
    SIGN_ATTEMPTS.labels(sign=sign, outcome=outcome).inc()
    SIGN_CONFIDENCE.labels(sign=sign).observe(confidence)


def record_request(route: str, status: int, seconds: float, stages: dict) -> None:
    HTTP_REQUESTS.labels(route=route, status=str(status)).inc()
    HTTP_DURATION.labels(route=route).observe(seconds)
    for name, ms in stages.items():
        STAGE_DURATION.labels(stage=name.removesuffix("_ms")).observe(ms / 1000)
