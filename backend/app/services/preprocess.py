import re
import string
import logging
from typing import Set, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cache stopwords and lemmatizer to avoid reloading on every function call
_STOPWORDS: Set[str] = set()
_LEMMATIZER: WordNetLemmatizer = None

def _initialize_nltk() -> None:
    """
    Ensure required NLTK resources are downloaded and initialize globals.
    """
    global _STOPWORDS, _LEMMATIZER
    resources = {
        'stopwords': 'corpora/stopwords',
        'wordnet': 'corpora/wordnet',
        'omw-1.4': 'corpora/omw-1.4'
    }
    
    for resource_name, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info(f"NLTK resource '{resource_name}' not found. Downloading...")
            try:
                nltk.download(resource_name, quiet=True)
            except Exception as e:
                logger.error(f"Failed to download NLTK resource '{resource_name}': {e}")
                raise RuntimeError(f"Required NLTK resource '{resource_name}' could not be loaded.") from e

    try:
        _STOPWORDS = set(stopwords.words('english'))
        _LEMMATIZER = WordNetLemmatizer()
        logger.info("NLTK preprocessing resources initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing NLTK stopwords/lemmatizer: {e}")
        raise RuntimeError("Failed to initialize NLTK objects.") from e

# Run NLTK initialization
_initialize_nltk()

def preprocess_text(text: str) -> str:
    """
    Cleans and preprocesses a raw string of text by applying the following steps:
    1. Convert to lowercase.
    2. Remove numbers.
    3. Remove punctuation.
    4. Tokenize by splitting on whitespaces.
    5. Remove English stopwords.
    6. Lemmatize words.
    7. Rejoin into a single string.

    Args:
        text (str): The raw text to preprocess.

    Returns:
        str: The fully cleaned and preprocessed text.
    """
    if not isinstance(text, str):
        logger.warning(f"Received non-string input of type {type(text)}. Converting to empty string.")
        return ""

    if not text.strip():
        return ""

    try:
        # Convert to lowercase
        text = text.lower()

        # Remove numbers
        text = re.sub(r'\d+', '', text)

        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))

        # Tokenize by whitespace
        words: List[str] = text.split()

        # Remove stopwords and empty tokens
        filtered_words: List[str] = [word for word in words if word and word not in _STOPWORDS]

        # Lemmatize words
        # Note: using default noun lemmatization which is standard and performant for TF-IDF pipelines
        lemmatized_words: List[str] = [_LEMMATIZER.lemmatize(word) for word in filtered_words]

        # Rejoin words with single space
        cleaned_text = " ".join(lemmatized_words)
        return cleaned_text

    except Exception as e:
        logger.error(f"Error occurred during text preprocessing: {e}", exc_info=True)
        # Return simple cleaned version as fallback instead of failing the entire request
        return text.strip().lower()
