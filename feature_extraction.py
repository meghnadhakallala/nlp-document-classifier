# feature_extraction.py

from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

def get_vectorizer(max_features: int = 5000, ngram_range=(1, 1)):
    """
    Initializes a TF-IDF vectorizer.
    Parameters:
        max_features: maximum number of features (most frequent terms to keep)
        ngram_range: tuple specifying n-grams to consider
    Returns:
        A scikit-learn TfidfVectorizer object
    """
    print(f"[INFO] Initializing TF-IDF Vectorizer with max_features={max_features} and ngram_range={ngram_range}")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range
    )
    return vectorizer

def fit_transform(vectorizer, X_train):
    """
    Fit TF-IDF vectorizer on training data and transform it.
    Parameters:
        vectorizer: a TfidfVectorizer instance
        X_train: list/array of training texts
    Returns:
        Transformed X_train matrix
    """
    print(f"[INFO] Fitting vectorizer on training data with {len(X_train)} documents...")
    X_train_transformed = vectorizer.fit_transform(X_train)
    feature_count = len(vectorizer.get_feature_names_out())
    print(f"[INFO] Vectorizer fitted. Number of features extracted: {feature_count}")
    print(f"[INFO] Training matrix shape: {X_train_transformed.shape}")
    return X_train_transformed

def transform(vectorizer, X_test):
    """
    Transform unseen data using an already fitted vectorizer.
    Parameters:
        vectorizer: a fitted TfidfVectorizer instance
        X_test: list/array of test texts
    Returns:
        Transformed X_test matrix
    """
    print(f"[INFO] Transforming {len(X_test)} unseen documents...")
    X_test_transformed = vectorizer.transform(X_test)
    print(f"[INFO] Test matrix shape: {X_test_transformed.shape}")
    return X_test_transformed

def save_vectorizer(vectorizer, path="tfidf_vectorizer.pkl"):
    """
    Save the fitted vectorizer to disk.
    Parameters:
        vectorizer: fitted TfidfVectorizer
        path: file path for saving
    """
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[INFO] Vectorizer successfully saved to '{path}'")

def load_vectorizer(path="tfidf_vectorizer.pkl"):
    """
    Load a previously saved vectorizer.
    Parameters:
        path: file path from which to load the vectorizer
    Returns:
        A TfidfVectorizer instance
    """
    print(f"[INFO] Loading vectorizer from '{path}'")
    with open(path, "rb") as f:
        vectorizer = pickle.load(f)
    feature_count = len(vectorizer.get_feature_names_out())
    print(f"[INFO] Vectorizer loaded. Number of features: {feature_count}")
    return vectorizer

# Example usage block for debugging / demonstration
if __name__ == "__main__":
    sample_docs = [
        "Machine learning is amazing.",
        "Data science uses statistics.",
        "Politics and business are closely related."
    ]

    print("[INFO] Creating vectorizer and transforming sample documents...")
    vec = get_vectorizer(max_features=10)
    X_train = fit_transform(vec, sample_docs)
    X_test = transform(vec, ["New document about machine learning."])
    save_vectorizer(vec)
    loaded_vec = load_vectorizer()
    X_test_loaded = transform(loaded_vec, ["Testing vectorizer load."])
