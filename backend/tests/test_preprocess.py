import pytest
from app.services.preprocess import preprocess_text

def test_preprocess_basic():
    """Test basic cleanup of standard sentence."""
    raw_text = "The quick brown foxes are jumping over the lazy dogs!"
    # 'the', 'are', 'over' are stopwords.
    # 'foxes' -> 'fox', 'dogs' -> 'dog', 'jumping' -> 'jumping' (standard lemmatizer noun default)
    # Lowercase, punctuation removed.
    expected = "quick brown fox jumping lazy dog"
    assert preprocess_text(raw_text) == expected

def test_preprocess_punctuation_and_numbers():
    """Test that numbers and punctuations are stripped."""
    raw_text = "Breaking News: COVID-19 case counts drop by 50%!"
    # '19', '50', ':', '-', '%', '!' removed
    # 'Breaking' -> 'breaking', 'News' -> 'news', 'COVID' -> 'covid'
    # 'case' -> 'case', 'counts' -> 'count', 'drop' -> 'drop', 'by' -> stopword (removed)
    expected = "breaking news covid case count drop"
    assert preprocess_text(raw_text) == expected

def test_preprocess_stopwords():
    """Test that standard English stopwords are removed."""
    raw_text = "I am writing a blog post about machine learning. It is very fun!"
    # 'i', 'am', 'a', 'about', 'it', 'is', 'very' are stopwords.
    expected = "writing blog post machine learning fun"
    assert preprocess_text(raw_text) == expected

def test_preprocess_lemmatization():
    """Test that plural nouns are correctly lemmatized to singular forms."""
    raw_text = "Scientists analyze various data collections and databases."
    # 'scientists' -> 'scientist', 'collections' -> 'collection', 'databases' -> 'database'
    # 'and' stopword
    expected = "scientist analyze various data collection database"
    assert preprocess_text(raw_text) == expected

def test_preprocess_empty_and_null_inputs():
    """Test behavior with empty strings, whitespaces, and invalid types."""
    assert preprocess_text("") == ""
    assert preprocess_text("   ") == ""
    # Should handle non-string inputs by returning empty string
    assert preprocess_text(None) == ""
    assert preprocess_text(12345) == ""
