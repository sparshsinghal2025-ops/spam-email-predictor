# 📧 Email Spam Detection System

A live, interactive web application that uses machine learning to analyze text messages and classify them as **SPAM** (unsolicited/malicious) or **HAM** (safe/legitimate) along with a real-time prediction confidence score.

🔗 **Live Demo:** [View Live App](https://streamlit.app)

---

## ✨ Features
*   **Real-time Inference**: Fast classification of subject lines or email bodies.
*   **Confidence Metrics**: Displays a precision metric bar showing the mathematical certainty of the model.
*   **Production Deployment**: Hosted publicly via Streamlit Community Cloud.
*   **Robust Text Processing**: Integrated text regex cleaning, case normalization, and punctuation removal.

---

## 📊 Model Performance Comparison

During development, multiple classifiers were evaluated on the dataset using a **TF-IDF vectorizer**. **Logistic Regression** achieved the highest performance metrics:

| Model | Accuracy | F1-Score | Status |
| :--- | :--- | :--- | :--- |
| **🥇 Logistic Regression** | **99.03%** | **0.9834** | **Selected** |
| 🥈 Random Forest Classifier | 98.26% | 0.9707 | Evaluated |
| 🥉 XGBoost Classifier | 97.39% | 0.9560 | Evaluated |
| 🎖️ Multinomial Naive Bayes | 96.43% | 0.9394 | Evaluated |

---

## 🛠️ Project Structure
```text
├── app_spam.py             # Main Streamlit web application frontend
├── SpamEmailPredictor.py   # Model training, hyperparameter tuning, and evaluation script
├── predict_spam.py         # Local terminal inference script for rapid testing
├── SpamClassifier.pkl      # Serialized pickle artifact (Model + TF-IDF Vectorizer)
├── requirements.txt        # Production Python library dependency manifest
└── README.md               # Project documentation
```

---

## 🚀 Local Installation & Setup

Follow these quick steps to get a local copy of this system running on your machine:

### 1. Clone the Repository
```bash
git clone https://github.com
cd YOUR_REPOSITORY_NAME
```

### 2. Install Project Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Run the Production Web App
Launch the interactive Streamlit dashboard:
```bash
streamlit run app_spam.py
```

---

## 🧠 Tech Stack & Libraries
*   **Core Logic:** Python
*   **Data Wrangling:** Pandas, NumPy
*   **Machine Learning:** Scikit-Learn, XGBoost
*   **Web Framework:** Streamlit
*   **Storage:** Pickle (Serialization)
