import pytest
from app.services.predictor import Predictor

@pytest.fixture(scope="module")
def predictor():
    """Fixture to initialize Predictor service once for all tests."""
    return Predictor()

def test_predictor_initialization(predictor):
    """Test that predictor initializes and loads model/vectorizer."""
    assert predictor.model is not None
    assert predictor.vectorizer is not None

def test_single_prediction_real(predictor):
    """Test prediction on real news sample text."""
    # Based on True.csv: "U.S. Congress passes landmark tax reform bill"
    text = "The United States Congress has passed the final version of the landmark tax reform bill."
    res = predictor.predict(text)
    
    assert isinstance(res, dict)
    assert "prediction" in res
    assert res["prediction"] in ["real", "fake"]
    assert "confidence" in res
    assert 0.0 <= res["confidence"] <= 1.0
    assert "probabilities" in res
    assert "fake" in res["probabilities"]
    assert "real" in res["probabilities"]
    assert "cleaned_text" in res
    assert len(res["cleaned_text"]) > 0

def test_single_prediction_fake(predictor):
    """Test prediction on fake news sample text."""
    # Based on Fake.csv: "Aliens Have Landed in Central Park"
    text = "Multiple eye witnesses report seeing a UFO land in Central Park and green men walking around."
    res = predictor.predict(text)
    
    assert isinstance(res, dict)
    assert res["prediction"] in ["real", "fake"]
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["cleaned_text"]) > 0

def test_prediction_empty_string(predictor):
    """Test that empty strings return a safe default 'fake' prediction."""
    res = predictor.predict("")
    assert res["prediction"] == "fake"
    assert res["confidence"] == 0.50
    assert res["probabilities"]["fake"] == 0.50
    assert res["probabilities"]["real"] == 0.50
    assert res["cleaned_text"] == ""

    res_spaces = predictor.predict("    ")
    assert res_spaces["prediction"] == "fake"
    assert res_spaces["cleaned_text"] == ""

def test_batch_prediction(predictor):
    """Test vectorized batch prediction."""
    texts = [
        "U.S. Congress passes landmark tax reform bill.",
        "Breaking: Aliens Have Landed in Central Park",
        "", # empty string test in batch
        "Senate approves new energy efficiency regulations."
    ]
    results = predictor.predict_batch(texts)
    
    assert isinstance(results, list)
    assert len(results) == 4
    
    # Verify index 2 is the empty string fallback
    assert results[2]["prediction"] == "fake"
    assert results[2]["confidence"] == 0.50
    assert results[2]["cleaned_text"] == ""
    
    # Verify other elements
    for idx, res in enumerate(results):
        assert isinstance(res, dict)
        assert "prediction" in res
        assert "confidence" in res
        assert "probabilities" in res
        assert "cleaned_text" in res
        if idx != 2:
            assert len(res["cleaned_text"]) > 0
