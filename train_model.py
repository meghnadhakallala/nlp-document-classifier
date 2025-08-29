# train_model.py

import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from data_preprocessing import preprocess_dataframe

# -------------------------------
# 1. Load preprocessed data
# -------------------------------
X_train, X_test, y_train, y_test = preprocess_dataframe("dataset.csv")

# Combine train and test for cross-validation
X_full = np.concatenate([X_train, X_test])
y_full = np.concatenate([y_train, y_test])

# -------------------------------
# 2. TF-IDF Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X_full_tfidf = vectorizer.fit_transform(X_full)

# -------------------------------
# 3. Train Naïve Bayes with 5-fold cross-validation
# -------------------------------
clf = MultinomialNB()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Performing 5-fold cross-validation...")
y_pred_cv = cross_val_predict(clf, X_full_tfidf, y_full, cv=cv)

# -------------------------------
# 4. Evaluate model
# -------------------------------
accuracy = accuracy_score(y_full, y_pred_cv)
print(f"\nCross-Validated Accuracy: {accuracy:.4f}\n")
print("Classification Report:\n")
print(classification_report(y_full, y_pred_cv))

# Confusion Matrix
cm = confusion_matrix(y_full, y_pred_cv, labels=np.unique(y_full))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=np.unique(y_full), yticklabels=np.unique(y_full))
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - 5-Fold CV")
plt.show()

# -------------------------------
# 5. Retrain on full dataset
# -------------------------------
clf.fit(X_full_tfidf, y_full)

# -------------------------------
# 6. Save model and vectorizer
# -------------------------------
joblib.dump(clf, "text_classifier_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("\nFinal model and vectorizer saved successfully.")
