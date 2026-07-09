import logging
from typing import Dict, Any, Union, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_metrics(
    y_true: Union[list, np.ndarray],
    y_pred: Union[list, np.ndarray],
    y_prob: Optional[Union[list, np.ndarray]] = None
) -> Dict[str, Any]:
    """
    Computes standard classification evaluation metrics.

    Args:
        y_true (list or np.ndarray): Ground truth target values.
        y_pred (list or np.ndarray): Predicted classes.
        y_prob (list or np.ndarray, optional): Predicted probabilities for the positive class.

    Returns:
        Dict[str, Any]: Dictionary containing accuracy, precision, recall, f1, 
                        confusion_matrix, and roc_auc.
    """
    try:
        # Standard metrics
        accuracy = float(accuracy_score(y_true, y_pred))
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        # Ensure correct unpacking even if class labels are singular
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            # Handle edge case where only one class is present in split
            tn = int(cm[0, 0]) if len(np.unique(y_true)) == 1 and np.unique(y_true)[0] == 0 else 0
            tp = int(cm[0, 0]) if len(np.unique(y_true)) == 1 and np.unique(y_true)[0] == 1 else 0
            fp, fn = 0, 0

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp)
            }
        }

        # ROC AUC
        if y_prob is not None:
            # Clean y_prob if it contains multidimensional probabilities (e.g. from predict_proba)
            if isinstance(y_prob, np.ndarray) and len(y_prob.shape) == 2:
                y_prob = y_prob[:, 1]
            try:
                roc_auc = float(roc_auc_score(y_true, y_prob))
                fpr, tpr, thresholds = roc_curve(y_true, y_prob)
                metrics["roc_auc"] = roc_auc
                metrics["roc_curve"] = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                    "thresholds": thresholds.tolist()
                }
            except Exception as e:
                logger.warning(f"Could not compute ROC curve data: {e}")
                metrics["roc_auc"] = 0.0
        else:
            metrics["roc_auc"] = 0.0

        return metrics

    except Exception as e:
        logger.error(f"Error calculating evaluation metrics: {e}", exc_info=True)
        raise e
