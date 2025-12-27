from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def bow_vectorizer(max_features=5000):
    """
    Bag of Words vectorizer
    """
    return CountVectorizer(
        max_features=max_features
    )


def tfidf_vectorizer(max_features=5000):
    """
    TF-IDF vectorizer
    """
    return TfidfVectorizer(
        max_features=max_features
    )
