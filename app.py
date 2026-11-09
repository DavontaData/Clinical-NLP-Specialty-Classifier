import streamlit as st

st.set_page_config(
    page_title="Clinical NLP Specialty Classifier",
    page_icon="🩺",
    layout="wide"
)

st.title("Clinical NLP Specialty Classifier")

st.write(
    "An NLP application for classifying "
    "clinical text into medical specialties."
)

import joblib
import os

from preprocessing import preprocess_clinical_text



vectorizer = joblib.load("tfidf_vectorizer.pkl")

model = joblib.load("tfidf_logistic_regression.pkl")
