import os

class Settings:
    PROJECT_NAME: str = "Fake News Prediction API"
    VERSION: str = "1.0.0"
    
    # Environment
    ENV: str = os.getenv("ENV", "development")
    
    # Model configuration
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    MODEL_DIR: str = os.path.join(BASE_DIR, 'app', 'model')
    MODEL_PATH: str = os.path.join(MODEL_DIR, 'fake_news_model.pkl')
    VECTORIZER_PATH: str = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
    METADATA_PATH: str = os.path.join(MODEL_DIR, 'model_metadata.pkl')

settings = Settings()

