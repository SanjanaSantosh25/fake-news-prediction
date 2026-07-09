import logging
from fastapi import Request, status
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelNotInitializedError(Exception):
    """Exception raised when prediction is requested but model artifacts are missing."""
    pass

async def file_not_found_exception_handler(request: Request, exc: FileNotFoundError) -> JSONResponse:
    """Handles missing file exceptions (e.g., when the model.pkl is not trained yet)."""
    logger.error(f"FileNotFoundError encountered on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "Service Unavailable",
            "message": "The machine learning model is not initialized on the server. Please run the training pipeline first.",
            "details": str(exc)
        }
    )

async def model_not_initialized_handler(request: Request, exc: ModelNotInitializedError) -> JSONResponse:
    """Handles explicit ModelNotInitializedError exceptions."""
    logger.error(f"ModelNotInitializedError encountered on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "Service Unavailable",
            "message": "The classifier or TF-IDF vectorizer could not be loaded into the server cache.",
            "details": str(exc)
        }
    )

async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catches all other unhandled exceptions and logs them."""
    logger.error(f"Unhandled exception occurred on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal Server Error",
            "message": "An unexpected error occurred processing your request.",
            "details": str(exc)
        }
    )
