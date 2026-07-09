# Fake News Prediction using Machine Learning

A production-ready machine learning project utilizing NLP and Classification models to predict whether a news article is fake or real.

## Project Structure

```text
fake-news-prediction/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── models/
│   │   ├── services/
│   │   │   ├── preprocess.py
│   │   │   ├── train_model.py
│   │   │   ├── predictor.py
│   │   │   ├── evaluation.py
│   │   │   └── model_loader.py
│   │   ├── model/
│   │   │   ├── fake_news_model.pkl
│   │   │   └── tfidf_vectorizer.pkl
│   │   └── main.py
│   │
│   ├── dataset/
│   │   ├── Fake.csv
│   │   └── True.csv
│   │
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── notebooks/
│   └── model_training.ipynb
│
├── docker-compose.yml
├── README.md
├── requirements.txt
└── .gitignore
```

## Features

1. **Preprocessing Pipeline**: Punctuation removal, lowercase conversion, numbers removal, stopwords filtering, and lemmatization.
2. **Feature Extraction**: TF-IDF vectorization.
3. **Machine Learning Classifier**: Multi-model comparison including Logistic Regression (primary), Passive Aggressive Classifier, Multinomial Naive Bayes, and Random Forest.
4. **FastAPI backend**: Production-ready API exposing training, prediction, batch prediction, and model metadata.
5. **Streamlit frontend**: Sleek UI dashboard with input forms, classification results, prediction confidence charts, and interactive preprocessing steps visualization.
6. **Docker containerization**: Full multi-container support with Docker Compose.
