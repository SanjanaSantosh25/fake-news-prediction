import os
import logging
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from app.services.preprocess import preprocess_text
from app.services.evaluation import calculate_metrics

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODEL_DIR = os.path.join(BASE_DIR, 'app', 'model')

def load_and_prepare_data(dataset_path: str = DATASET_DIR) -> pd.DataFrame:
    """
    Loads Fake.csv and True.csv datasets, combines, and shuffles them.
    Label Mapping:
        0 = Fake News
        1 = Real News (True)
    """
    fake_path = os.path.join(dataset_path, 'Fake.csv')
    true_path = os.path.join(dataset_path, 'True.csv')

    if not os.path.exists(fake_path) or not os.path.exists(true_path):
        raise FileNotFoundError(
            f"Dataset files not found in {dataset_path}. Please ensure Fake.csv and True.csv exist."
        )

    logger.info("Loading dataset files...")
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)

    # Assign labels
    df_fake['label'] = 0
    df_true['label'] = 1

    # Concatenate and shuffle
    df = pd.concat([df_fake, df_true], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Combine Title and Text to leverage complete textual signals
    df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')
    
    logger.info(f"Loaded {len(df)} total rows ({len(df_fake)} Fake, {len(df_true)} True).")
    return df

def run_training_pipeline(test_size: float = 0.2, random_state: int = 42) -> Tuple[Any, TfidfVectorizer, Dict[str, Dict[str, Any]]]:
    """
    Runs the entire training pipeline:
    1. Loads dataset
    2. Preprocesses text
    3. Splits train/test sets
    4. Extracts TF-IDF features
    5. Trains and compares Logistic Regression, Passive Aggressive, Naive Bayes, and Random Forest
    6. Selects and saves the best model
    """
    # Create model output directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_and_prepare_data()

    logger.info("Preprocessing text. This might take a few moments...")
    df['cleaned_content'] = df['content'].apply(preprocess_text)

    # Remove any empty rows after preprocessing
    df = df[df['cleaned_content'] != ""].reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("Dataset is too small to perform model training after preprocessing.")

    logger.info("Splitting dataset into train and test sets...")
    X = df['cleaned_content']
    y = df['label']

    # Adjust test split stratify if we have extremely few samples (e.g. testing)
    stratify = y if len(np.unique(y)) > 1 and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    logger.info("Extracting TF-IDF features...")
    # Clean stopwords removed in pre-processing, focus on top 5000 terms, range 1-2 words
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Initialize models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Passive Aggressive Classifier": PassiveAggressiveClassifier(max_iter=1000, random_state=random_state, early_stopping=False),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    }

    results: Dict[str, Dict[str, Any]] = {}
    best_model_name = ""
    best_f1_score = -1.0
    best_model = None

    logger.info("Training and evaluating models...")
    for name, model in models.items():
        logger.info(f"Training model: {name}")
        model.fit(X_train_vec, y_train)

        # Predictions
        y_pred = model.predict(X_test_vec)

        # Get positive class probabilities or decision function mapped to probabilities
        y_prob = None
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test_vec)[:, 1]
        elif hasattr(model, "decision_function"):
            decision = model.decision_function(X_test_vec)
            # Sigmoid activation to transform to probability space [0, 1]
            y_prob = 1 / (1 + np.exp(-decision))

        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        results[name] = metrics

        f1 = metrics["f1_score"]
        acc = metrics["accuracy"]
        logger.info(f"[{name}] Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")

        # Primary model is Logistic Regression, but we save the absolute best performing model based on F1 Score
        # In case of tie, select Logistic Regression
        if f1 > best_f1_score:
            best_f1_score = f1
            best_model_name = name
            best_model = model
        elif f1 == best_f1_score and name == "Logistic Regression":
            best_model_name = name
            best_model = model

    logger.info(f"Best Performing Model: {best_model_name} with F1-Score of {best_f1_score:.4f}")

    # Save best model and vectorizer
    model_save_path = os.path.join(MODEL_DIR, 'fake_news_model.pkl')
    vec_save_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')

    logger.info(f"Saving artifacts: model to {model_save_path}, vectorizer to {vec_save_path}")
    joblib.dump(best_model, model_save_path)
    joblib.dump(vectorizer, vec_save_path)
    
    # Save a small text file with model metadata info
    metadata = {
        "best_model_name": best_model_name,
        "metrics": results[best_model_name]
    }
    joblib.dump(metadata, os.path.join(MODEL_DIR, 'model_metadata.pkl'))

    logger.info("Pipeline run complete.")
    return best_model, vectorizer, results

if __name__ == '__main__':
    run_training_pipeline()
