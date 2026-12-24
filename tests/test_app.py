import base64
import io

import pytest
from PIL import Image

import app as aquasense
from inference import PredictionResult


def result(name, accuracy, matched=True):
    return PredictionResult(name=name, species_id=7, distance=accuracy, accuracy=accuracy, matched=matched,
                            image_id=None, annotation_id=None, drawn_fish_id=None)


@pytest.fixture
def client():
    return aquasense.app.test_client()


@pytest.fixture
def photo():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "teal").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_no_match_is_reported(client, photo, monkeypatch):
    guesses = [result("Abramis brama", 0.05, matched=False), result("Esox lucius", 0.01, matched=False)]
    monkeypatch.setattr(aquasense, "classifier", lambda image: guesses)
    body = client.post("/analyse", json={"data": photo}).get_json()
    assert "No confident match" in body["html"]
    assert body["predictions"] == []


def test_species_are_ranked_and_escaped(client, photo, monkeypatch):
    names = ["a", "b", "c", "d", "<b>e</b>", "f"]
    results = [result(name, 0.80 + i / 100) for i, name in enumerate(names)]
    monkeypatch.setattr(aquasense, "classifier", lambda image: results)
    body = client.post("/analyse", json={"data": photo}).get_json()
    assert [p["name"] for p in body["predictions"]] == ["f", "<b>e</b>", "d", "c", "b"]
    assert body["predictions"][0] == {"name": "f", "species_id": 7, "confidence": 0.85}
    assert "&lt;b&gt;e&lt;/b&gt;" in body["html"]
    assert "<b>" not in body["html"]


def test_data_url_is_accepted(client, photo, monkeypatch):
    monkeypatch.setattr(aquasense, "classifier", lambda image: [result(f"{image.mode} {image.size}", 0.9)])
    body = client.post("/analyse", json={"data": f"data:image/png;base64,{photo}"}).get_json()
    assert body["predictions"][0]["name"] == "RGB (8, 8)"


def test_exif_rotation_is_applied():
    image = Image.new("RGB", (8, 4))
    exif = image.getexif()
    exif[0x0112] = 6  # orientation: rotated by 90 degrees
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert aquasense._decode_image(base64.b64encode(buffer.getvalue()).decode()).size == (4, 8)


@pytest.mark.parametrize("payload", [{}, {"data": ""}, {"data": 5}, {"data": "not base64!"}, {"data": "aGVsbG8="}])
def test_bad_input_is_rejected(client, monkeypatch, payload):
    monkeypatch.setattr(aquasense, "classifier", lambda image: [])
    response = client.post("/analyse", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_failed_inference_hides_the_details(client, photo, monkeypatch):
    def fail(image):
        raise RuntimeError("secret path")

    monkeypatch.setattr(aquasense, "classifier", fail)
    response = client.post("/analyse", json={"data": photo})
    assert response.status_code == 500
    assert "secret path" not in response.get_data(as_text=True)


def test_large_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(aquasense, "classifier", lambda image: [])
    limit = aquasense.app.config["MAX_CONTENT_LENGTH"]
    response = client.post("/analyse", data=b"0" * (limit + 1), content_type="application/json")
    assert response.status_code == 413


def test_missing_model_is_reported(client, photo):
    response = client.post("/analyse", json={"data": photo})
    assert response.status_code == 503
    assert "missing.ckpt" in response.get_json()["details"]
    assert client.get("/health").get_json()["model_loaded"] is False


@pytest.mark.parametrize("path", ["/", "/ai", "/library"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_library_lists_every_species(client):
    page = client.get("/library").get_data(as_text=True)
    assert len(aquasense.SPECIES) == 639
    assert page.count("<li ") == 639
    assert "Salmo trutta" in page
