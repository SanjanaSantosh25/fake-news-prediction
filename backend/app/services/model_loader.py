import os
import logging
import joblib
from typing import Tuple, Any, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Resolve absolute paths relative to this file
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(CURRENT_DIR)
MODEL_DIR = os.path.join(APP_DIR, 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'fake_news_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')

class ModelLoader:
    """
    Utility class to load and cache model and vectorizer artifacts from disk.
    Prevents reading binary files on every prediction request.
    """
    _model: Optional[Any] = None
    _vectorizer: Optional[Any] = None

    @classmethod
    def load_artifacts(cls) -> Tuple[Any, Any]:
        """
        Loads the trained model and TF-IDF vectorizer from disk.
        Caches them inside class attributes to optimize inference latency.

        Returns:
            Tuple[Any, Any]: (Model object, Vectorizer object)

        Raises:
            FileNotFoundError: If either model or vectorizer files are missing.
            RuntimeError: If deserialization fails.
        """
        if cls._model is not None and cls._vectorizer is not None:
            return cls._model, cls._vectorizer

        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model file not found at expected path: {MODEL_PATH}")
            raise FileNotFoundError(
                f"Model file not found at: {MODEL_PATH}. Please execute the training pipeline first."
            )

        if not os.path.exists(VECTORIZER_PATH):
            logger.error(f"Vectorizer file not found at expected path: {VECTORIZER_PATH}")
            raise FileNotFoundError(
                f"Vectorizer file not found at: {VECTORIZER_PATH}. Please execute the training pipeline first."
            )

        try:
            logger.info(f"Loading classifier binary from: {MODEL_PATH}")
            cls._model = joblib.load(MODEL_PATH)
            
            logger.info(f"Loading TF-IDF vectorizer binary from: {VECTORIZER_PATH}")
            cls._vectorizer = joblib.load(VECTORIZER_PATH)
            
            logger.info("Model and Vectorizer loaded successfully into cache.")
            return cls._model, cls._vectorizer
            
        except Exception as e:
            logger.error(f"Failed to deserialize model artifacts: {e}", exc_info=True)
            # Reset values to ensure we attempt reload next time
            cls._model = None
            cls._vectorizer = None
            raise RuntimeError(f"Failed to load machine learning artifacts from disk: {e}") from e

    @classmethod
    def clear_cache(cls) -> None:
        """Clears cached model and vectorizer (useful for reloading models after training)."""
        cls._model = None
        cls._vectorizer = None
        logger.info("ModelLoader cache cleared.")
