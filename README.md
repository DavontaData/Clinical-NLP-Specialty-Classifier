# Clinical NLP Specialty Classifier

An end-to-end Clinical Natural Language Processing application that classifies unstructured clinical notes into medical specialties using and comparing traditional TF-IDF NLP with transformer-based Bio_ClinicalBERT representations.

## Project Overview

Clinical documentation contains large amounts of unstructured text that can be difficult to organize and route efficiently.

This project investigates two NLP approaches for automated medical specialty classification:

1. **TF-IDF + Logistic Regression**
2. **Bio_ClinicalBERT + Logistic Regression**

The models are deployed through an interactive Streamlit application that allows users to enter clinical documentation and receive specialty predictions with probability estimates.

> ⚠️ This application is an educational AI prototype and is not intended for clinical diagnosis, medical decision-making, or patient care.

---

## Dataset

**Medical Transcriptions Dataset**

- 4,964 clinical notes
- 40 medical specialties
- Unstructured clinical documentation
- Multi-class classification problem

The clinical notes were cleaned and prepared for natural language processing before model development.

---

## NLP Approaches

### 1. TF-IDF + Logistic Regression

The traditional NLP pipeline represents clinical documentation using Term Frequency-Inverse Document Frequency (TF-IDF) features.

```text
Clinical Note
     ↓
Text Preprocessing
     ↓
TF-IDF Vectorization
     ↓
Tuned / Balanced Logistic Regression
     ↓
Medical Specialty Prediction