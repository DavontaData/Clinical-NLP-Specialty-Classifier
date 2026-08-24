# Clinical NLP Specialty Classifier

## Automated Medical Specialty Classification from Unstructured Clinical Notes

**Python | Pandas | NLTK | Scikit-learn | TF-IDF | Logistic Regression | Naive Bayes | Bio_ClinicalBERT | PyTorch | Hugging Face Transformers | Streamlit | GitHub Actions | Azure**

> **Project Status:** End-to-end Clinical NLP pipeline completed. The Streamlit application is deployed through Azure App Service with GitHub Actions CI/CD.

---

## 🚀 Live Application

**Clinical NLP Specialty Classifier**

[🚀 Launch the Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-bke3ftb2eegbc5bm.canadacentral-01.azurewebsites.net/)

---

## 💻 GitHub Repository

[Clinical-NLP-Specialty-Classifier](https://github.com/DavontaData/Clinical-NLP-Specialty-Classifier)

---

# Project Overview

Healthcare organizations generate large amounts of unstructured clinical documentation, including medical transcriptions, consultation notes, discharge summaries, operative reports, and specialty-specific documentation.

This information contains valuable clinical knowledge, but because it is stored as free text, it cannot be directly used by traditional machine-learning algorithms.

This project develops an end-to-end **Clinical Natural Language Processing (NLP)** pipeline to classify clinical transcription documents into their corresponding medical specialties.

The project progresses from traditional NLP and classical machine learning to transformer-based clinical language representations using **Bio_ClinicalBERT**.

The complete workflow includes:

```text
Clinical Documentation
        ↓
Data Quality Assessment
        ↓
Data Cleaning
        ↓
Clinical Text Preprocessing
        ↓
Exploratory Text Analysis
        ↓
TF-IDF Feature Engineering
        ↓
Classical NLP Models
        ↓
Class-Imbalance Analysis
        ↓
Hyperparameter Tuning
        ↓
Bio_ClinicalBERT Embeddings
        ↓
Model Comparison
        ↓
Model Selection
        ↓
Model Serialization
        ↓
Streamlit Application
        ↓
GitHub
        ↓
GitHub Actions CI/CD
        ↓
Azure App Service
        ↓
Public Web Application