import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import pickle
import warnings

warnings.filterwarnings('ignore')

# ===== 1. LOAD DATA =====
# Replace this path with your local path to the spam_ham_dataset.csv
df = pd.read_csv(r"E:\Beginner ML projects datasets\spam_ham_dataset.csv\spam_ham_dataset.csv")  

# Fill missing values in text columns with empty strings
df['text'] = df['text'].fillna("")

# Data Cleaning Function for Raw Text
def clean_text(text):
    text = text.replace("Subject:", "")  # Remove Subject header prefix
    text = text.lower()                  # Lowercase conversion
    text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove special characters
    return text.strip()

df['clean_text'] = df['text'].apply(clean_text)

# ===== 2. SPLIT DATA =====
# Separate features and target label (label_num: 0 for ham, 1 for spam)
X = df['clean_text']
y = df['label_num']

# Split the text data BEFORE vectorization to prevent data leakage
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Text Feature Extraction using TF-IDF (Replaces ColumnTransformer/Scaler)
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vectorized = vectorizer.fit_transform(X_train_raw)
X_test_vectorized = vectorizer.transform(X_test_raw)

# ===== 3. MODELS + TUNING (CLASSIFIERS) =====
rf_estimators = [100, 200, 300]
rf_splits = [2, 5, 10]
xgb_estimators = [100, 200]
xgb_depths = [3, 5, 7]

models = {
    "NaiveBayes": {
        "model": MultinomialNB(),
        "params": {"alpha": [0.01, 0.1, 0.5, 1.0]}
    },
    "LogisticRegression": {
        "model": LogisticRegression(random_state=42, max_iter=1000),
        "params": {"C": [0.01, 0.1, 1, 10, 100]}
    },
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": rf_estimators,
            "max_depth": [10, 20, None],
            "min_samples_split": rf_splits
        }
    },
    "XGBoost": {
        "model": XGBClassifier(random_state=42, eval_metric='logloss'),
        "params": {
            "n_estimators": xgb_estimators,
            "max_depth": xgb_depths,
            "learning_rate": [0.01, 0.1, 0.2]
        }
    }
}

results = {}

print("Training models... grab chai ☕")
print("-" * 40)

for name, config in models.items():
    model = config["model"]
    params = config["params"]

    # Hyperparameter tuning optimizing for F1-Score (crucial for imbalanced data)
    search = RandomizedSearchCV(
        model, params, n_iter=10, cv=3,
        scoring='f1', random_state=42, n_jobs=-1
    )
    search.fit(X_train_vectorized, y_train)
    best_model = search.best_estimator_
    print(f"{name}: Tuning done. Best params = {search.best_params_}")

    # Evaluate on validation subset
    y_pred = best_model.predict(X_test_vectorized)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results[name] = {"Accuracy": acc, "F1": f1, "Model": best_model}

# ===== 4. SHOW WINNER =====
print("\n" + "="*40)
print("FINAL RESULTS")
print("="*40)

# Sort based on F1-Score performance
for name, scores in sorted(results.items(), key=lambda x: x[1]['F1'], reverse=True):
    print(f"{name:18} | Accuracy = {scores['Accuracy']:.4f} | F1-Score = {scores['F1']:.4f}")

winner_name = max(results, key=lambda x: results[x]['F1'])
print("\n🏆 WINNER:", winner_name)
print(f"Best F1-Score: {results[winner_name]['F1']:.4f}")

# ===== 5. EXPORT ARTIFACTS =====
# Bundle classifier and text vectorizer together into a single pickle artifact
artifacts = {
    'model': results[winner_name]['Model'],
    'vectorizer': vectorizer
}

with open('SpamClassifier.pkl', 'wb') as f:
    pickle.dump(artifacts, f)

print("\nModel and text vectorizer saved cleanly to SpamClassifier.pkl")
