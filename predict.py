# predict.py

import joblib
from data_preprocessing import clean_text
import numpy as np

# Load saved model and vectorizer
clf = joblib.load("text_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_text(text: str):
    """
    Returns predicted label and class probabilities for a single text input.
    """
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    
    # Predicted label
    label = clf.predict(vec)[0]
    
    # Probabilities for all classes
    proba = clf.predict_proba(vec)[0]
    classes = clf.classes_
    class_probs = {cls: f"{p*100:.2f}%" for cls, p in zip(classes, proba)}
    
    return label, class_probs

if __name__ == "__main__":
    # Interactive test
    while True:
        text_input = input("Enter text (or 'exit' to quit): ")
        if text_input.lower() == "exit":
            break
        label, probs = predict_text(text_input)
        print(f"\nPredicted Label: {label}")
        print("Class Probabilities:")
        for cls, p in probs.items():
            print(f"  {cls}: {p}")
        print()
