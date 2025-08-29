# data_preprocessing.py

import pandas as pd
import re
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
import nltk

# Ensure nltk resources are downloaded
nltk.download('punkt')
nltk.download('stopwords')

# Initialize preprocessing tools
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    """Clean a single text document: lowercase, remove non-alphabetic, tokenize, remove stopwords, stem."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

def preprocess_dataframe(file_path: str, text_column="text", label_column="label"):
    """Load CSV, clean text, split into train/test sets."""
    df = pd.read_csv(file_path)
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError(f"Columns '{text_column}' or '{label_column}' not found in dataset")
    
    df["clean_text"] = df[text_column].apply(clean_text)
    X = df["clean_text"].values
    y = df[label_column].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

# Optional standalone run preview
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_dataframe("dataset.csv")
    print("Preview of cleaned training data:")
    print(X_train[:5])
    print("Training labels preview:", y_train[:5])
