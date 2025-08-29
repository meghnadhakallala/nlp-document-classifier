from flask import Flask, render_template, request
import joblib
from data_preprocessing import clean_text

# Initialize Flask app
app = Flask(__name__)

# Load trained model and vectorizer
clf = joblib.load("text_classifier_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_text(text: str):
    """Return predicted label and confidence per category."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    probs = clf.predict_proba(vec)[0]  # probability for each class
    classes = clf.classes_
    confidence = {cls: round(prob*100, 2) for cls, prob in zip(classes, probs)}
    predicted_label = classes[probs.argmax()]
    return predicted_label, confidence

# Home page
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', query=None, prediction=None, confidence=None)

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    query = request.form.get('query')
    if query:
        label, confidence = predict_text(query)
    else:
        label, confidence = None, None
    return render_template('index.html', query=query, prediction=label, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)
