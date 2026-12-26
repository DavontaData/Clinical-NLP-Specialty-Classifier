# Clinical NLP Specialty Classifier

### An End-to-End Clinical Natural Language Processing and Machine Learning Pipeline

**Author:** Davonta Carruth

## 1. Project Overview

Healthcare organizations generate substantial amounts of unstructured clinical text, including physician notes, operative reports, discharge summaries, and medical transcriptions. These documents contain valuable clinical information that can support research, healthcare analytics, and clinical informatics.

Natural Language Processing (NLP) provides computational methods for processing, representing, and analyzing human language. When combined with machine learning, NLP can identify patterns in clinical documentation and perform downstream classification tasks.

This project develops an end-to-end Clinical NLP pipeline designed to classify medical transcription documents into their corresponding medical specialties using the textual content of each document.

The project investigates how traditional machine learning approaches compare with transformer-based language representations for clinical text classification. It evaluates TF-IDF feature engineering combined with conventional machine learning classifiers against pretrained Bio_ClinicalBERT contextual embeddings combined with Logistic Regression.

The selected machine learning model is integrated into an interactive Streamlit application where users can enter clinical text and receive predicted medical specialties.

**Live Application:** [Launch the Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-3xsqixwtfssw49rhu9wzdx.streamlit.app/)

**Deployment:** Publicly hosted on Streamlit Community Cloud.

## 2. Research Question

**Can Natural Language Processing and Machine Learning classify clinical notes into their corresponding medical specialties using only the text contained within the notes, and how does a traditional TF-IDF representation compare with pretrained Bio_ClinicalBERT contextual representations for this classification task?**

## 3. Project Objectives

1. Develop a reproducible clinical text preprocessing pipeline.
2. Investigate the distribution of medical specialties and examine class imbalance.
3. Develop and compare traditional machine learning models using TF-IDF representations and transformer-based Bio_ClinicalBERT contextual embeddings.
4. Evaluate model performance using multiple classification metrics, emphasizing Macro F1-score.
5. Integrate the selected model into an interactive Streamlit application.

## 4. Dataset and Research Scope

The project uses the Medical Transcriptions (MTSamples) dataset.

The cleaned working dataset contains **4,964 clinical transcription documents across 40 medical specialties**.

The classification task uses the textual content of each document to predict its corresponding medical specialty.

The research focuses on text-based specialty classification rather than diagnosis prediction, treatment recommendations, or automated clinical decision-making.

## 5. End-to-End Clinical NLP Workflow

### Phase 1: Data Acquisition and Quality Assessment
- Load and examine the clinical transcription dataset.
- Assess missing values and duplicate records.
- Clean and prepare the working dataset.
- Examine specialty distribution and class imbalance.

### Phase 2: Exploratory Data Analysis
- Analyze the distribution of medical specialties.
- Examine document length and text characteristics.
- Investigate differences in class representation.
- Identify challenges associated with imbalanced classification.

### Phase 3: Clinical Text Preprocessing
- Convert text to lowercase.
- Remove punctuation and special characters.
- Normalize whitespace.
- Tokenize clinical text.
- Remove stopwords while preserving clinically meaningful negations.
- Apply lemmatization.

### Phase 4: Traditional NLP and Feature Engineering

Clinical documents are transformed into numerical representations using Term Frequency–Inverse Document Frequency (TF-IDF).

The TF-IDF vectorizer uses a maximum of 5,000 features.

### Phase 5: Machine Learning Model Development

The following configurations were evaluated:

- TF-IDF + Balanced Logistic Regression
- TF-IDF + Balanced Multinomial Naive Bayes
- TF-IDF + Tuned Balanced Logistic Regression

### Phase 6: Transformer-Based NLP

Pretrained Bio_ClinicalBERT contextual embeddings were generated to investigate the use of contextual language representations for medical specialty classification.

The extracted 768-dimensional embeddings were used as input features for Balanced Logistic Regression.

ClinicalBERT was used as a frozen pretrained feature extractor rather than being fine-tuned end-to-end.

### Phase 7: Model Evaluation and Comparison

Models were evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score

Macro F1-score was emphasized because it gives equal importance to each specialty, reducing the influence of larger classes on the overall evaluation.

Additional analysis included model comparison, cross-validation, calibration, and error analysis.

### Phase 8: Model Selection and Serialization

TF-IDF + Balanced Logistic Regression was selected as the final model based on its highest reported Macro F1-score.

The trained model and associated TF-IDF vectorizer were serialized using joblib for reuse within the application.

### Phase 9: Streamlit Application Development

The selected machine learning model was integrated into an interactive Streamlit application.

The application allows users to:

- Enter clinical transcription text.
- Process text using the project's preprocessing pipeline.
- Transform processed text into TF-IDF features.
- Generate a predicted medical specialty.
- View the model-generated probability.
- Review the top three predicted specialties.
- Explore research findings and model performance comparisons.

### Phase 10: Cloud Deployment

The application was deployed using Streamlit Community Cloud and connected to the project's GitHub repository.

**Live Application:** [Open the Clinical NLP Application](https://clinical-nlp-specialty-classifier-3xsqixwtfssw49rhu9wzdx.streamlit.app/)

## 6. Model Performance and Experimental Findings

The following table summarizes the reported held-out test results.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Balanced Logistic Regression | 34.04% | 34.36% | 52.32% | **39.11%** | 30.05% |
| TF-IDF + Balanced Multinomial Naive Bayes | 33.33% | 33.97% | **60.82%** | 38.39% | 29.24% |
| TF-IDF + Tuned Balanced Logistic Regression | 34.04% | 34.36% | 52.32% | **39.11%** | 30.05% |
| Bio_ClinicalBERT Embeddings + Balanced Logistic Regression | 26.89% | 21.51% | 30.11% | 24.06% | 23.77% |

### Key Findings

- TF-IDF + Balanced Logistic Regression achieved the highest Macro F1-score among the evaluated configurations.
- Balanced Multinomial Naive Bayes achieved the highest Macro Recall among the TF-IDF configurations.
- Hyperparameter tuning produced identical reported test performance to the untuned Logistic Regression configuration.
- The frozen Bio_ClinicalBERT embedding approach did not outperform the selected TF-IDF model in this experiment.

These findings reflect the specific dataset and experimental configurations evaluated. They do not establish that TF-IDF is universally superior to transformer-based models.

## 7. Final Model Selection

TF-IDF + Balanced Logistic Regression was selected as the final model based on its highest Macro F1-score of **39.11%**.

Class weighting was used to address the dataset's imbalanced specialty distribution and improve the model's consideration of less-represented specialties.

This model provides the prediction engine for the deployed Streamlit application.

## 8. Application Architecture

The application follows a modular prediction architecture:

```text
Clinical Text Input
        ↓
Streamlit Interface
        ↓
Clinical Text Preprocessing
        ↓
TF-IDF Transformation
        ↓
Balanced Logistic Regression
        ↓
Predicted Medical Specialty
        ↓
Prediction Results
```

### Main Application Components

- `app.py`: Streamlit application interface and prediction workflow.
- `preprocessing.py`: Clinical text preprocessing functions.
- `tfidf_vectorizer.pkl`: Serialized TF-IDF feature transformer.
- `tfidf_logistic_regression.pkl`: Serialized selected classification model.

Additional model artifacts are retained for research and experimental comparison.

## 9. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| NLP preprocessing | NLTK |
| Traditional NLP | Scikit-learn TF-IDF |
| Transformer-based NLP | Bio_ClinicalBERT |
| Machine learning | Logistic Regression, Multinomial Naive Bayes |
| Model evaluation | Scikit-learn |
| Model serialization | Joblib |
| Application development | Streamlit |
| Version control | Git and GitHub |
| Cloud deployment | Streamlit Community Cloud |

## 10. Healthcare Applications and Research Considerations

Automated medical specialty classification may have potential applications in healthcare data organization, clinical document analysis, research data preparation, and the organization of unstructured clinical documentation.

However, specialty classification remains challenging, particularly when medical specialties have limited representation in the dataset.

This application is an experimental research prototype. It is not intended for clinical diagnosis, treatment recommendations, autonomous clinical decision-making, or direct use in patient care.

Clinical validation, external dataset evaluation, bias assessment, and further model development would be necessary before considering real-world healthcare implementation.

Only fictional or appropriately de-identified clinical text should be used when demonstrating the application.

## 11. Project Significance

This project demonstrates the integration of clinical text processing, traditional machine learning, transformer-based NLP, statistical model evaluation, and application development within a healthcare-focused data science workflow.

It provides practical experience in developing reproducible NLP pipelines, evaluating alternative text representations, managing trained model artifacts, and integrating machine learning models into an interactive application.

The project demonstrates how a research question can be translated into a computational workflow, from dataset preparation and experimentation to model selection and cloud deployment.

## 12. Project Status

**Research and model development:** Completed

**Model comparison and selection:** Completed

**Model serialization:** Completed

**Streamlit application:** Deployed

**Cloud deployment:** Completed using Streamlit Community Cloud

**Live Application:** [Launch Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-3xsqixwtfssw49rhu9wzdx.streamlit.app/)

---

**Author:** Davonta Carruth

**GitHub Repository:** [Clinical NLP Specialty Classifier](https://github.com/DavontaData/Clinical-NLP-Specialty-Classifier)
