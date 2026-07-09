import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="module")
def client():
    """Fixture to provide a FastAPI TestClient."""
    with TestClient(app) as c:
        yield c

def test_health_endpoint(client):
    """Test the health check endpoint returns 200 and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "project" in data

def test_model_info_endpoint(client):
    """Test the model-info endpoint returns 200 and details the active model."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert "metrics" in data
    assert isinstance(data["metrics"], dict)

def test_predict_endpoint_success(client):
    """Test single item prediction success with standard article."""
    payload = {
        "title": "US Reform Passes Congress",
        "text": "The House and Senate successfully voted to approve the new tax reform legislation today."
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] in ["real", "fake"]
    assert "confidence" in data
    assert 0.0 <= data["confidence"] <= 1.0
    assert "probabilities" in data
    assert "cleaned_text" in data

def test_predict_endpoint_empty_inputs(client):
    """Test single prediction behavior with empty inputs."""
    payload = {
        "title": "",
        "text": "     "
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "fake"
    assert data["confidence"] == 0.50
    assert data["cleaned_text"] == ""

def test_predict_batch_endpoint_success(client):
    """Test batch prediction runs and returns array of results."""
    payload = {
        "articles": [
            {
                "title": "Tax bill approved",
                "text": "Congress voted to pass the legislation."
            },
            {
                "title": "UFO spotted in New York",
                "text": "Witnesses claim alien spacecraft hovered above Manhattan."
            }
        ]
    }
    response = client.post("/predict-batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert isinstance(data["predictions"], list)
    assert len(data["predictions"]) == 2
    for pred in data["predictions"]:
        assert "prediction" in pred
        assert "confidence" in pred
        assert "probabilities" in pred
        assert "cleaned_text" in pred
