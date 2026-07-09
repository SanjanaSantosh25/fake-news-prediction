from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PredictRequest(BaseModel):
    """Schema representing a single news article prediction request."""
    title: Optional[str] = Field(default="", description="The title of the news article")
    text: str = Field(..., description="The main text content of the news article")

    model_config = {
        "json_schema_extra": {
            "example": {
                "title": "Breaking News: UFO Landed",
                "text": "A massive spacecraft landed in Central Park today. Green aliens emerged and greeted the crowds."
            }
        }
    }

class PredictResponse(BaseModel):
    """Schema representing the prediction response for a single news article."""
    prediction: str = Field(..., description="The model prediction: 'real' or 'fake'")
    confidence: float = Field(..., description="The confidence score (probability of the predicted class)")
    probabilities: Dict[str, float] = Field(..., description="Probability breakdown for each class")
    cleaned_text: str = Field(..., description="The preprocessed text content that was evaluated by the model")

class PredictBatchRequest(BaseModel):
    """Schema representing a batch of news articles for prediction."""
    articles: List[PredictRequest] = Field(..., description="List of articles to predict")

    model_config = {
        "json_schema_extra": {
            "example": {
                "articles": [
                    {
                        "title": "Tax Reform Approved",
                        "text": "U.S. Congress has passed the landmark tax reform bill today after hours of deliberation."
                    },
                    {
                        "title": "Aliens Land",
                        "text": "Eyewitnesses reported seeing green aliens landing near the Empire State Building."
                    }
                ]
            }
        }
    }

class PredictBatchResponse(BaseModel):
    """Schema representing prediction responses for a batch of news articles."""
    predictions: List[PredictResponse] = Field(..., description="List of prediction results")

class ModelInfoResponse(BaseModel):
    """Schema representing metadata and performance metrics of the active model."""
    model_name: str = Field(..., description="The name of the classifier model")
    metrics: Dict[str, Any] = Field(..., description="Model evaluation performance metrics on the test dataset")
