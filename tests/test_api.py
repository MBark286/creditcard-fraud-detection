"""
Integration tests for the FastAPI app.

These exercise the app through TestClient (lifespan included), loading the
real artifacts in artifacts/. This is the test that would have caught the
model/scaler/feature_names format mismatches between the training pipeline
and the API's loader.
"""
import io

import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.api.dependencies import ModelState, get_model_state


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def unloaded_client():
    """Client whose ModelState reports no model loaded (degraded mode)."""
    app.dependency_overrides[get_model_state] = lambda: ModelState()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["scaler_loaded"] is True
    assert body["inference_backend"] == "onnx"


def test_predict_single_valid_input(client):
    features = " ".join(["0.1"] * 29)
    response = client.post("/api/predict/single", json={"features": features})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_level"] in ("LOW", "MEDIUM", "HIGH")


def test_predict_single_wrong_feature_count_returns_400(client):
    response = client.post("/api/predict/single", json={"features": "1 2 3"})
    assert response.status_code == 400


def test_predict_single_rejects_nan_token(client):
    features = " ".join(["0.1"] * 28 + ["nan"])
    response = client.post("/api/predict/single", json={"features": features})
    assert response.status_code == 400
    assert "finite" in response.json()["detail"]


def test_read_index_returns_404_when_static_file_missing(client, monkeypatch, tmp_path):
    from src.core import settings

    # src/api/app.py does `from src.core import settings`, binding the same
    # shared Settings object — mutating it here is visible there too.
    monkeypatch.setattr(settings, "STATIC_DIR", tmp_path)
    response = client.get("/")
    assert response.status_code == 404


def test_generate_csv_returns_requested_row_count(client):
    response = client.post("/api/generate/csv", json={"n_samples": 50, "fraud_rate": 0.2})
    assert response.status_code == 200
    body = response.json()
    assert body["total_rows"] == 50
    assert body["fraud_count"] == 10


def test_predict_batch_round_trips_generated_csv(client):
    gen_response = client.post("/api/generate/csv", json={"n_samples": 30, "fraud_rate": 0.2})
    csv_content = gen_response.json()["csv_content"]

    files = {"file": ("transactions.csv", io.BytesIO(csv_content.encode()), "text/csv")}
    response = client.post("/api/predict/batch", files=files)

    assert response.status_code == 200
    body = response.json()
    assert body["total_transactions"] == 30
    assert len(body["all_results"]) == 30


def test_predict_batch_rejects_non_csv_upload(client):
    files = {"file": ("data.txt", io.BytesIO(b"not a csv"), "text/plain")}
    response = client.post("/api/predict/batch", files=files)
    assert response.status_code == 400


def test_predict_batch_rejects_csv_with_missing_columns(client):
    files = {"file": ("data.csv", io.BytesIO(b"a,b,c\n1,2,3\n"), "text/csv")}
    response = client.post("/api/predict/batch", files=files)
    assert response.status_code == 400


def test_predict_batch_rejects_malformed_csv_as_invalid_csv(client):
    """
    Regression test: pandas.errors.ParserError is itself a ValueError
    subclass, so a preceding `except ValueError` branch used to swallow it
    before the more specific "Invalid CSV" handler could ever run. A row
    with more fields than the header (the C parser's ParserError case)
    must surface that specific message.
    """
    malformed = b"V1,V2,V3\n1,2,3\n4,5,6,7,8\n"
    files = {"file": ("data.csv", io.BytesIO(malformed), "text/csv")}
    response = client.post("/api/predict/batch", files=files)
    assert response.status_code == 400
    assert "Invalid CSV" in response.json()["detail"]


def test_predict_batch_rejects_blank_cell_as_nan(client):
    gen_response = client.post("/api/generate/csv", json={"n_samples": 30, "fraud_rate": 0.2})
    csv_content = gen_response.json()["csv_content"]
    # Blank out one Amount cell (second data row, last column) — pandas
    # parses it as NaN with no error of its own.
    lines = csv_content.splitlines()
    fields = lines[2].split(",")
    fields[-1] = ""
    lines[2] = ",".join(fields)
    broken_csv = "\n".join(lines).encode()

    files = {"file": ("transactions.csv", io.BytesIO(broken_csv), "text/csv")}
    response = client.post("/api/predict/batch", files=files)

    assert response.status_code == 400
    assert "finite" in response.json()["detail"]


def test_generate_csv_rejects_out_of_range_n_samples(client):
    response = client.post("/api/generate/csv", json={"n_samples": 5, "fraud_rate": 0.1})
    assert response.status_code == 422


def test_generate_csv_rejects_out_of_range_fraud_rate(client):
    response = client.post("/api/generate/csv", json={"n_samples": 100, "fraud_rate": 1.5})
    assert response.status_code == 422


def test_health_reports_degraded_when_model_not_loaded(unloaded_client):
    response = unloaded_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False
    assert body["threshold"] is None


def test_predict_single_returns_503_when_model_not_loaded(unloaded_client):
    features = " ".join(["0.1"] * 29)
    response = unloaded_client.post("/api/predict/single", json={"features": features})
    assert response.status_code == 503


def test_predict_batch_returns_503_when_model_not_loaded(unloaded_client):
    files = {"file": ("data.csv", io.BytesIO(b"a,b,c\n1,2,3\n"), "text/csv")}
    response = unloaded_client.post("/api/predict/batch", files=files)
    assert response.status_code == 503


def test_load_artifacts_raises_on_missing_directory(tmp_path):
    state = ModelState()
    with pytest.raises(FileNotFoundError):
        state.load_artifacts(str(tmp_path / "does-not-exist"))
    assert state.is_loaded is False


def test_load_artifacts_falls_back_to_pickle_when_onnx_file_missing(tmp_path):
    """
    With INFERENCE_BACKEND left at its "onnx" default, a directory with
    valid pickle artifacts but no model.onnx must still load successfully
    — via the documented pickle fallback — rather than leaving the API
    unable to start.
    """
    import shutil

    from src.core import settings

    for name in ("feature_names.json", "metrics.json", "model_data.pkl", "scaler.pkl"):
        shutil.copy(settings.ARTIFACTS_DIR / name, tmp_path / name)
    # Deliberately no model.onnx copied.

    state = ModelState()
    state.load_artifacts(str(tmp_path))

    assert state.is_loaded
    assert state.backend_name == "pickle"


def test_load_artifacts_uses_pickle_when_explicitly_configured(monkeypatch):
    """INFERENCE_BACKEND="pickle" should skip the ONNX attempt entirely."""
    from src.core import settings

    monkeypatch.setattr(settings, "INFERENCE_BACKEND", "pickle")

    state = ModelState()
    state.load_artifacts()

    assert state.is_loaded
    assert state.backend_name == "pickle"
