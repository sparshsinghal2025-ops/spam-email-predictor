import streamlit as st
import pickle
import re

# 1. Page Configuration
st.set_page_config(page_title="Spam Classifier", page_icon="📧")

st.title("📧 Email Spam Detection System")
st.write("Analyze text messages for spam patterns using machine learning.")
st.markdown("---")

# 2. Direct File Loading
try:
    with open('SpamClassifier.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    model = artifacts['model']
    vectorizer = artifacts['vectorizer']
except Exception as e:
    st.error(f"Error loading model file: {e}")
    st.stop()

# 3. Text Cleaning Helper
def clean_custom_text(text):
    text = text.replace("Subject:", "")
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.strip()

# 4. User Input Fields
email_input = st.text_area("Paste email text here:", height=150)

if st.button("Analyze Email", type="primary"):
    if not email_input.strip():
        st.warning("Please enter some text first.")
    else:
        # Run inference pipeline
        cleaned = clean_custom_text(email_input)
        vectorized = vectorizer.transform([cleaned])
        
        # Get binary prediction and probability matrix
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0] # [prob_ham, prob_spam]
        
        st.subheader("Analysis Result:")
        
        if prediction == 1:
            confidence = probabilities[1] * 100
            st.error(f"🚨 WARNING: This email is classified as SPAM.")
            st.metric(label="Model Confidence", value=f"{confidence:.2f}%")
            st.progress(int(confidence))
        else:
            confidence = probabilities[0] * 100
            st.success(f"✅ SAFE: This email is classified as HAM.")
            st.metric(label="Model Confidence", value=f"{confidence:.2f}%")
            st.progress(int(confidence))
