import logging
import numpy as np
from typing import List, Dict, Any, Union

from app.services.preprocess import preprocess_text
from app.services.model_loader import ModelLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Predictor:
    """
    Service class responsible for running single and batch text inference.
    Handles data transformation, model execution, and confidence calculation.
    """
    def __init__(self) -> None:
        try:
            self.model, self.vectorizer = ModelLoader.load_artifacts()
            logger.info("Predictor successfully initialized with loaded model.")
        except Exception as e:
            logger.error(f"Predictor failed to initialize: {e}")
            raise e

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Runs prediction on a single news article text.

        Args:
            text (str): The raw input news text.

        Returns:
            Dict[str, Any]: Dictionary containing prediction, confidence, probability breakdown, 
                            and cleaned text.
        """
        cleaned = preprocess_text(text)
        
        # Guard case for empty strings after preprocessing
        if not cleaned:
            return {
                "prediction": "fake",
                "confidence": 0.50,
                "probabilities": {
                    "fake": 0.50,
                    "real": 0.50
                },
                "cleaned_text": ""
            }

        try:
            # Transform text using vectorizer
            vec = self.vectorizer.transform([cleaned])
            
            # Predict class label (0 = Fake, 1 = Real)
            pred_class = int(self.model.predict(vec)[0])
            
            # Determine prediction probabilities
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(vec)[0]
            elif hasattr(self.model, "decision_function"):
                decision = self.model.decision_function(vec)[0]
                prob_real = 1 / (1 + np.exp(-decision))  # Sigmoid conversion
                probs = np.array([1 - prob_real, prob_real])
            else:
                # Fallback in case of missing capability
                probs = np.array([0.5, 0.5])
                probs[pred_class] = 1.0

            confidence = float(probs[pred_class])
            label = "real" if pred_class == 1 else "fake"

            return {
                "prediction": label,
                "confidence": confidence,
                "probabilities": {
                    "fake": float(probs[0]),
                    "real": float(probs[1])
                },
                "cleaned_text": cleaned
            }

        except Exception as e:
            logger.error(f"Error during single-item prediction: {e}", exc_info=True)
            raise RuntimeError(f"Prediction failed: {e}") from e

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Runs vectorized prediction on a list of news texts.

        Args:
            texts (List[str]): List of raw news texts.

        Returns:
            List[Dict[str, Any]]: List of dictionaries containing predictions for each text.
        """
        if not isinstance(texts, list):
            raise TypeError("Input 'texts' must be a list of strings.")

        if not texts:
            return []

        # Preprocess all inputs
        cleaned_list = [preprocess_text(t) for t in texts]

        # Identify which inputs are empty to skip model invocation and return mock predictions
        results: List[Dict[str, Any]] = [None] * len(texts)
        valid_indices: List[int] = []
        valid_cleaned: List[str] = []

        for idx, cleaned in enumerate(cleaned_list):
            if not cleaned:
                results[idx] = {
                    "prediction": "fake",
                    "confidence": 0.50,
                    "probabilities": {
                        "fake": 0.50,
                        "real": 0.50
                    },
                    "cleaned_text": ""
                }
            else:
                valid_indices.append(idx)
                valid_cleaned.append(cleaned)

        # If there are valid inputs, run them through the model in a single vectorized batch
        if valid_cleaned:
            try:
                # Transform all valid strings at once
                vec_batch = self.vectorizer.transform(valid_cleaned)
                
                # Model predictions
                pred_classes = self.model.predict(vec_batch)
                
                # Probabilities
                if hasattr(self.model, "predict_proba"):
                    probs_batch = self.model.predict_proba(vec_batch)
                elif hasattr(self.model, "decision_function"):
                    decisions = self.model.decision_function(vec_batch)
                    prob_reals = 1 / (1 + np.exp(-decisions))
                    probs_batch = np.column_stack((1 - prob_reals, prob_reals))
                else:
                    probs_batch = np.full((len(valid_cleaned), 2), 0.5)
                    for i, p in enumerate(pred_classes):
                        probs_batch[i, p] = 1.0

                # Construct results for valid inputs
                for idx_in_valid, orig_idx in enumerate(valid_indices):
                    pred_class = int(pred_classes[idx_in_valid])
                    probs = probs_batch[idx_in_valid]
                    confidence = float(probs[pred_class])
                    label = "real" if pred_class == 1 else "fake"

                    results[orig_idx] = {
                        "prediction": label,
                        "confidence": confidence,
                        "probabilities": {
                            "fake": float(probs[0]),
                            "real": float(probs[1])
                        },
                        "cleaned_text": valid_cleaned[idx_in_valid]
                    }

            except Exception as e:
                logger.error(f"Error during batch prediction: {e}", exc_info=True)
                raise RuntimeError(f"Batch prediction failed: {e}") from e

        return results
