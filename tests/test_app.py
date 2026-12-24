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
