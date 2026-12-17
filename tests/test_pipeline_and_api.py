from pathlib import Path
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import app
from pipeline.evaluate import EVAL_PATH, evaluate_version
from pipeline.run_pipeline import step_prepare, step_validate

client = TestClient(app)


def test_health_and_version() -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    version_resp = client.get("/version")
    assert version_resp.status_code == 200
    body = version_resp.json()
    assert "model_version" in body
    assert "supported_categories" in body


def test_predict_success() -> None:
    resp = client.post("/predict", json={"text": "??? ??? ????? ? ????? ??????? ???????"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["category"] in {"billing", "delivery", "account", "invalid"}
    assert "request_id" in data and len(data["request_id"]) > 0
    assert "model_version" in data


def test_predict_empty_rejected() -> None:
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 400


def test_quality_gate_pass_and_block(tmp_path: Path, monkeypatch) -> None:
    assert step_prepare(EVAL_PATH) is True

    fake_artifacts = tmp_path / "artifacts"
    fake_artifacts.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("pipeline.evaluate.ARTIFACTS_DIR", fake_artifacts)
    monkeypatch.setattr("pipeline.run_pipeline.Path", lambda p="": fake_artifacts.parent / p if str(p) == "artifacts" else Path(p))

    assert evaluate_version(version="candidate-v0.2", threshold=0.85) == 0
    assert step_validate(version="candidate-v0.2", threshold=0.85) is True

    assert evaluate_version(version="candidate-v0.2", threshold=0.90) == 1
    assert step_validate(version="candidate-v0.2", threshold=0.90) is False
