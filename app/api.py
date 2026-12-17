import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model import TicketClassifier, is_invalid_text

MODEL_VERSION = os.getenv("MODEL_VERSION", "candidate-v0.2")
LOG_FILE = Path(os.getenv("LOG_FILE", "artifacts/api_requests.jsonl"))

app = FastAPI(title="Ticket Classifier API", version=MODEL_VERSION)
classifier = TicketClassifier(version=MODEL_VERSION)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Support ticket text")


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    category: str
    confidence: float
    is_invalid: bool
    latency_ms: float


def _write_log(entry: dict[str, Any]) -> None:
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass
    print(json.dumps(entry, ensure_ascii=False))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/version")
def version() -> dict[str, Any]:
    return {
        "model_version": MODEL_VERSION,
        "classifier_version": getattr(classifier, "version", MODEL_VERSION),
        "supported_categories": ["billing", "delivery", "account", "invalid"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    start = time.perf_counter()
    raw_text = payload.text

    if not raw_text or not raw_text.strip():
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        _write_log(
            {
                "request_id": request_id,
                "model_version": MODEL_VERSION,
                "status": "rejected_empty",
                "input_len": len(raw_text or ""),
                "latency_ms": latency_ms,
            }
        )
        raise HTTPException(status_code=400, detail="Ticket text must not be empty.")

    invalid_flag = is_invalid_text(raw_text)
    if invalid_flag:
        category = "invalid"
        confidence = 1.0
    else:
        pred = classifier.predict(raw_text)
        if isinstance(pred, dict):
            category = str(pred.get("category", "invalid"))
            confidence = float(pred.get("confidence", 0.0))
        elif isinstance(pred, tuple) and len(pred) >= 2:
            category = str(pred[0])
            confidence = float(pred[1])
        else:
            category = str(pred)
            confidence = 1.0

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    _write_log(
        {
            "request_id": request_id,
            "model_version": MODEL_VERSION,
            "status": "ok",
            "category": category,
            "is_invalid": invalid_flag,
            "input_len": len(raw_text),
            "latency_ms": latency_ms,
        }
    )

    return PredictResponse(
        request_id=request_id,
        model_version=MODEL_VERSION,
        category=category,
        confidence=round(confidence, 4),
        is_invalid=invalid_flag,
        latency_ms=latency_ms,
    )
