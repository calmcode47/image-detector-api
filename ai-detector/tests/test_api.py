"""Integration tests for the FastAPI endpoints."""
import io
import pytest
from PIL import Image
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))


def make_test_image(color=(128, 128, 128), size=(224, 224)) -> bytes:
    """Create a solid-color test image as bytes."""
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.server import app
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert data["status"] in ("ok", "degraded")
    assert "model_loaded" in data
    assert "model_version" in data
    assert "device" in data
    assert "threshold" in data
    assert "uptime_seconds" in data
    assert "uptime_human" in data
    assert "memory_rss_mb" in data
    assert "memory_vms_mb" in data
    assert "timestamp" in data
    assert data["uptime_seconds"] >= 0


def test_health_endpoint_fields(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] in ("ok", "degraded")
    assert "uptime_seconds" in data
    assert "memory_rss_mb" in data
    assert data["memory_rss_mb"] > 0


def test_status_endpoint(client):
    r = client.get("/api/status")
    assert r.status_code == 200


def test_predict_valid_image(client):
    img_bytes = make_test_image()
    r = client.post(
        "/api/predict",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert r.status_code == 200
    data = r.json()
    assert "verdict" in data
    assert data["verdict"] in ("AI_GENERATED", "REAL_PHOTO")
    assert 0 <= data["confidence"] <= 100
    assert 0 <= data["ai_probability"] <= 100
    assert 0 <= data["real_probability"] <= 100
    # Probabilities should sum to ~100
    assert abs(data["ai_probability"] + data["real_probability"] - 100) < 0.5


def test_predict_with_gradcam(client):
    img_bytes = make_test_image()
    r = client.post(
        "/api/predict?explain=true",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert r.status_code == 200
    data = r.json()
    if data.get("gradcam_image"):
        assert data["gradcam_image"].startswith("data:image")


def test_predict_rejects_large_file(client):
    # 11MB of zeros — exceeds 10MB limit
    big_bytes = b"\x00" * (11 * 1024 * 1024)
    r = client.post(
        "/api/predict",
        files={"file": ("big.jpg", big_bytes, "image/jpeg")},
    )
    assert r.status_code == 413


def test_predict_rejects_invalid_file(client):
    r = client.post(
        "/api/predict",
        files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
    )
    assert r.status_code == 400


def test_confidence_is_rounded(client):
    img_bytes = make_test_image()
    r = client.post(
        "/api/predict",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    data = r.json()
    # Confidence should be rounded to 1 decimal place
    conf_str = str(data["confidence"])
    if "." in conf_str:
        decimals = len(conf_str.split(".")[1])
        assert decimals <= 1, f"Confidence has too many decimals: {data['confidence']}"
