import os
import joblib
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.exceptions import (
    ModelNotInitializedError,
    file_not_found_exception_handler,
    model_not_initialized_handler,
    global_exception_handler
)
from app.models.schemas import (
    PredictRequest,
    PredictResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    ModelInfoResponse
)
from app.services.predictor import Predictor
from app.services.model_loader import ModelLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Global predictor instance
_predictor: Predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events."""
    global _predictor
    logger.info("Initializing Fake News Prediction API...")
    try:
        # Pre-load predictor cache on startup if model files exist
        _predictor = Predictor()
        logger.info("Predictor warmed up successfully.")
    except Exception as e:
        logger.warning(
            f"Failed to initialize predictor on startup: {e}. "
            "Server is running, but prediction endpoints will return 503 until a model is trained."
        )
    yield
    logger.info("Shutting down Fake News Prediction API...")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-ready API for predicting whether news articles are real or fake using Machine Learning.",
    lifespan=lifespan
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register exception handlers
app.add_exception_handler(FileNotFoundError, file_not_found_exception_handler)
app.add_exception_handler(ModelNotInitializedError, model_not_initialized_handler)
app.add_exception_handler(Exception, global_exception_handler)

def get_predictor() -> Predictor:
    """Dependency injection to fetch the predictor instance with lazy loading support."""
    global _predictor
    if _predictor is None:
        try:
            logger.info("Attempting lazy initialization of Predictor...")
            _predictor = Predictor()
        except Exception as e:
            logger.error(f"Lazy initialization of Predictor failed: {e}")
            raise ModelNotInitializedError("Machine learning model and vectorizer are not ready on the server.") from e
    return _predictor

@app.get("/health")
def health_check():
    """Simple health check endpoint to check API viability."""
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION
    }

@app.post("/predict", response_model=PredictResponse, status_code=status.HTTP_200_OK)
def predict_news(payload: PredictRequest, predictor_service: Predictor = Depends(get_predictor)):
    """
    Predicts if a single news article is 'real' or 'fake' based on its title and text.
    """
    # Concatenate title and text, aligning with training inputs
    full_text = f"{payload.title} {payload.text}".strip()
    result = predictor_service.predict(full_text)
    return result

@app.post("/predict-batch", response_model=PredictBatchResponse, status_code=status.HTTP_200_OK)
def predict_batch_news(payload: PredictBatchRequest, predictor_service: Predictor = Depends(get_predictor)):
    """
    Predicts labels for a batch of news articles.
    """
    full_texts = [f"{article.title} {article.text}".strip() for article in payload.articles]
    results = predictor_service.predict_batch(full_texts)
    return {"predictions": results}

@app.get("/model-info", response_model=ModelInfoResponse, status_code=status.HTTP_200_OK)
def get_model_info():
    """
    Fetches the metadata and training performance stats for the currently active model.
    """
    metadata_path = settings.METADATA_PATH
    if os.path.exists(metadata_path):
        try:
            logger.info(f"Loading metadata from: {metadata_path}")
            meta = joblib.load(metadata_path)
            return {
                "model_name": meta.get("best_model_name", "Unknown Classifier"),
                "metrics": meta.get("metrics", {})
            }
        except Exception as e:
            logger.error(f"Error loading model metadata file: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error reading model metadata: {e}"
            )
    else:
        # Fallback to inspecting the classifier file directly if metadata.pkl is missing
        try:
            model, _ = ModelLoader.load_artifacts()
            return {
                "model_name": type(model).__name__,
                "metrics": {"info": "Model file exists, but training metadata file is missing."}
            }
        except Exception as e:
            raise FileNotFoundError(
                "No trained model or metadata found on disk. Please run the training pipeline first."
            ) from e
