import streamlit as st
import pickle
import re

# 1. Page Configuration (Must be the absolute first Streamlit command)
st.set_page_config(page_title="Spam Classifier", page_icon="📧")

st.title("📧 Email Spam Detection System")
st.write("Analyze text messages for spam patterns using machine learning.")
st.markdown("---")

# 2. Direct File Loading (No caching decorators to prevent Python 3.13 hangs)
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
        prediction = model.predict(vectorized)[0]
        
        # Display explicit container boxes
        st.subheader("Analysis Result:")
        if prediction == 1:
            st.error("🚨 WARNING: This email is classified as SPAM.")
        else:
            st.success("✅ SAFE: This email is classified as HAM.")
