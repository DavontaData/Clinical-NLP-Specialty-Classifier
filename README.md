# Clinical NLP Specialty Classifier

### An End-to-End Clinical Natural Language Processing and Machine Learning Pipeline

**Author:** Davonta Carruth

## 1. Project Overview

Healthcare organizations generate substantial amounts of unstructured clinical text, including physician notes, operative reports, discharge summaries, and medical transcriptions. These documents contain valuable clinical information that can support research, healthcare analytics, and clinical informatics. However, because clinical documentation is primarily written in free text, extracting meaningful information and organizing it into structured categories can be challenging.

Natural Language Processing (NLP) provides computational methods for processing, representing, and analyzing human language. When combined with machine learning, NLP can be used to identify patterns in clinical documentation and perform downstream classification tasks.

This project develops an end-to-end Clinical NLP pipeline designed to classify medical transcription documents into their corresponding medical specialties using the textual content of each document.

The project investigates how traditional machine learning approaches compare with transformer-based language representations for clinical text classification. It evaluates TF-IDF feature engineering combined with conventional machine learning classifiers against pretrained Bio_ClinicalBERT contextual embeddings combined with Logistic Regression.

Beyond model development and evaluation, the selected machine learning model is integrated into a Streamlit application. The application provides an interactive interface where users can enter clinical text and receive predicted medical specialties and associated model probabilities.

**Live Application:** [Open Clinical NLP Specialty Classifier](https://cautious-system-7vj6r6q6w7q62rv9p-8501.app.github.dev/)

**Deployment Note:** This is a GitHub Codespaces forwarded-port preview. The application link may only be accessible while the Codespace and Streamlit server are running and the port is shared with the appropriate access setting.

The overall objective is to demonstrate how clinical text can be transformed into machine-readable features, analyzed through machine learning, evaluated systematically, and integrated into an interactive NLP application.

## 2. Research Question

**Can Natural Language Processing and Machine Learning classify clinical notes into their corresponding medical specialties using only the text contained within the notes, and how does a traditional TF-IDF representation compare with pretrained Bio_ClinicalBERT contextual representations for this classification task?**

## 3. Project Objectives

The project has five primary objectives:

1. Develop a reproducible clinical text preprocessing pipeline to prepare unstructured medical transcription documents for machine learning.
2. Investigate the distribution of medical specialties and examine class imbalance within the dataset.
3. Develop and compare traditional machine learning models using TF-IDF representations and a transformer-based approach using Bio_ClinicalBERT contextual embeddings.
4. Evaluate model performance using multiple classification metrics, emphasizing Macro F1-score to account for differences in specialty representation.
5. Integrate the selected model into an interactive Streamlit application that demonstrates the practical implementation of the trained NLP pipeline.

## 4. Dataset and Research Scope

The project uses the Medical Transcriptions (MTSamples) dataset.

The dataset contains clinical transcription documents associated with different medical specialties. The classification task uses the text contained within each document to predict its corresponding specialty.

The dataset was cleaned to produce a working collection of **4,964 clinical transcription documents** across **40 medical specialties**.

The research focuses on text-based specialty classification rather than diagnosis prediction, treatment recommendations, or automated clinical decision-making.

## 5. End-to-End Clinical NLP Workflow

The project follows a structured machine learning workflow.

### Phase 1: Data Acquisition and Quality Assessment

- Load the clinical transcription dataset.
- Examine dataset structure and variable types.
- Assess missing values and duplicate records.
- Clean and prepare the working dataset.
- Examine specialty distribution and class imbalance.

### Phase 2: Exploratory Data Analysis

- Analyze the distribution of medical specialties.
- Examine document length and text characteristics.
- Investigate differences in class representation.
- Identify potential challenges associated with imbalanced classification.

### Phase 3: Clinical Text Preprocessing

- Convert text to lowercase.
- Remove punctuation and special characters.
- Normalize whitespace.
- Tokenize clinical text.
- Remove stopwords while preserving clinically meaningful negations.
- Apply lemmatization.

### Phase 4: Traditional NLP and Feature Engineering

Clinical documents are transformed into numerical representations using Term Frequency–Inverse Document Frequency (TF-IDF).

The TF-IDF vectorizer uses a maximum of 5,000 features to represent clinical text for conventional machine learning algorithms.

### Phase 5: Machine Learning Model Development

The following model configurations were evaluated:

- TF-IDF + Balanced Logistic Regression
- TF-IDF + Balanced Multinomial Naive Bayes
- TF-IDF + Tuned Balanced Logistic Regression

The experiments investigate classifier performance, class imbalance handling, and hyperparameter optimization.

### Phase 6: Transformer-Based NLP

Pretrained Bio_ClinicalBERT contextual embeddings were generated to investigate whether contextual language representations improve medical specialty classification.

The extracted embeddings were used as input features for a class-balanced Logistic Regression classifier.

Bio_ClinicalBERT was evaluated as a frozen pretrained feature extractor rather than being fine-tuned end-to-end for the classification task.

### Phase 7: Model Evaluation and Comparison

Models were evaluated using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score

Macro F1-score was emphasized as the primary model-selection metric because it gives equal importance to each specialty, reducing the influence of larger classes on the overall evaluation.

Additional analysis included model comparison, error analysis, and interpretation of classification performance.

### Phase 8: Model Selection and Serialization

Following model evaluation, TF-IDF + Balanced Logistic Regression was selected as the final model based on its highest held-out test Macro F1-score.

The trained model and its associated TF-IDF vectorizer were serialized using Joblib to support reuse within the application without requiring model retraining each time the application starts.

### Phase 9: Streamlit Application Development

The selected machine learning model was integrated into a Streamlit application.

The application connects the clinical text preprocessing function, TF-IDF feature transformation, and trained Logistic Regression classifier into a single prediction workflow.

The application currently provides:

- Interactive clinical text input.
- Clinical text preprocessing.
- TF-IDF feature transformation.
- Automated medical specialty classification.
- Top-three predicted specialty results.
- Associated model probabilities.
- Model performance comparisons.
- Research findings and interpretation.
- Research limitations and future directions.

The live application uses **TF-IDF + Balanced Logistic Regression**. Bio_ClinicalBERT and Naive Bayes are included in the research evaluation and model comparison but are not currently used for live predictions.

**Live Application:** [Open Clinical NLP Specialty Classifier](https://cautious-system-7vj6r6q6w7q62rv9p-8501.app.github.dev/)

### Phase 10: Deployment and Application Engineering

The final development stage focuses on preparing the application for online deployment and improving its reliability.

Engineering considerations include:

- Dependency and environment management.
- Model artifact management.
- Application performance and model loading.
- Input validation and error handling.
- Reproducibility and documentation.
- Cloud deployment.

## 6. Model Performance and Experimental Findings

The following results were obtained from the held-out test evaluation:

| Model Configuration | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Balanced Logistic Regression | 34.04% | 34.36% | 52.32% | **39.11%** | 30.05% |
| TF-IDF + Balanced Multinomial Naive Bayes | 33.33% | 33.97% | **60.82%** | 38.39% | 29.24% |
| TF-IDF + Tuned Balanced Logistic Regression | 34.04% | 34.36% | 52.32% | **39.11%** | 30.05% |
| Bio_ClinicalBERT Embeddings + Balanced Logistic Regression | 26.89% | 21.51% | 30.11% | 24.06% | 23.77% |

### Key Experimental Findings

**TF-IDF + Balanced Logistic Regression**

This model achieved the highest Macro F1-score of **39.11%**, making it the selected model for the Streamlit application.

**TF-IDF + Balanced Multinomial Naive Bayes**

This model achieved the highest Macro Recall of **60.82%**, demonstrating a different performance tradeoff across the
