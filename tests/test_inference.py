import pytest
import os
from src.inference.clip_predictor import CLIPPredictor
from src.inference.zero_shot_refiner import ZeroShotRefiner

class TestInference:
    @pytest.fixture
    def clip_predictor(self):
        return CLIPPredictor()
    
    @pytest.fixture
    def zero_shot_refiner(self):
        return ZeroShotRefiner()
    
    def test_clip_initialization(self, clip_predictor):
        assert clip_predictor.model is not None
        assert clip_predictor.processor is not None
    
    def test_zero_shot_initialization(self, zero_shot_refiner):
        assert zero_shot_refiner.zero_shot_classifier is not None

# tests/test_api.py
from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"

def test_predict_invalid_file():
    response = client.post(
        "/predict",
        files={"image": ("test.txt", "some text data", "text/plain")}
    )
    assert response.status_code == 400