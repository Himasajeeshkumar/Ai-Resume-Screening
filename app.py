# ==============================
# AI RESUME SCREENING STREAMLIT APP
# ==============================

import streamlit as st
import torch
import re
import pdfplumber
import numpy as np
import joblib

from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.metrics.pairwise import cosine_similarity


# ==============================
# 1️⃣ TEXT CLEANING
# ==============================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)   # remove punctuation
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# ==============================
# 2️⃣ LOAD TRAINED MODEL
# ==============================

model = DistilBertForSequenceClassification.from_pretrained("saved_model")
tokenizer = DistilBertTokenizerFast.from_pretrained("saved_model")
label_encoder = joblib.load("saved_model/label_encoder.pkl")

model.eval()


# ==============================
# 3️⃣ JOB DESCRIPTION
# ==============================

job_description = """
Machine Learning Engineer required.
Skills: Python, TensorFlow, PyTorch, NLP, deep learning,
scikit-learn, data preprocessing, feature engineering,
model training, SQL, pandas, numpy.
"""

# Skills list for matching
skills = [
    "python", "tensorflow", "pytorch", "machine learning",
    "deep learning", "nlp", "sql", "pandas", "numpy",
    "scikit learn", "data preprocessing",
    "feature engineering", "model training"
]


# ==============================
# 4️⃣ STREAMLIT UI
# ==============================

st.title("AI Resume Screening System")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if uploaded_file is not None:

    # Extract text from uploaded PDF
    with pdfplumber.open(uploaded_file) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text() or ""

    cleaned = clean_text(text)

    # ==============================
    # 5️⃣ CATEGORY PREDICTION
    # ==============================

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        embedding = model.distilbert(**inputs).last_hidden_state.mean(dim=1).numpy()

    predicted_class = torch.argmax(logits, dim=1).item()
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]

    # ==============================
    # 6️⃣ SEMANTIC SIMILARITY
    # ==============================

    job_inputs = tokenizer(
        clean_text(job_description),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        job_embedding = model.distilbert(**job_inputs).last_hidden_state.mean(dim=1).numpy()

    similarity = cosine_similarity(embedding, job_embedding)[0][0] * 100

    # ==============================
    # 7️⃣ SKILL MATCHING
    # ==============================

    skill_count = sum(skill in cleaned for skill in skills)
    skill_percentage = (skill_count / len(skills)) * 100

    # ==============================
    # 8️⃣ FINAL SCORING
    # ==============================

    final_score = 0.75 * similarity + 0.25 * skill_percentage
    if final_score >= 50:
        shortlisted = "YES"
    elif final_score >= 35:
        shortlisted = "Maybe"
    else:
        shortlisted = "NO"

    # ==============================
    # 9️⃣ DISPLAY RESULTS
    # ==============================

    st.subheader("Results")

    st.write("Predicted Category:", predicted_label)
    st.write("Semantic Similarity Score:", round(similarity, 2))
    st.write("Matched Skills:", skill_count)
    st.write("Final Score:", round(final_score, 2))
    st.write("Shortlisted:", shortlisted)