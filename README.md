# Clinical NLP Specialty Classifier
### An End-to-End Clinical Natural Language Processing and Machine Learning Pipeline

**Author:** Davonta Carruth

## 1. Project Overview

Healthcare organizations generate substantial amounts of unstructured clinical text, including physician notes, operative reports, discharge summaries, and medical transcriptions. These documents contain valuable clinical information that can support research, healthcare analytics, and clinical informatics. However, because clinical documentation is primarily written in free text, extracting meaningful information and organizing it into structured categories can be challenging.

Natural Language Processing (NLP) provides computational methods for processing, representing, and analyzing human language. When combined with machine learning, NLP can be used to identify patterns in clinical documentation and perform downstream classification tasks.

This project develops an end-to-end Clinical NLP pipeline designed to classify medical transcription documents into their corresponding medical specialties using the textual content of each document.

The project investigates how traditional machine learning approaches compare with transformer-based language representations for clinical text classification. It evaluates TF-IDF feature engineering combined with conventional machine learning classifiers against pretrained ClinicalBERT contextual embeddings combined with Logistic Regression.

Beyond model development and evaluation, the selected machine learning model is integrated into a Streamlit application. The application provides an interactive interface where users can enter clinical text and receive a predicted medical specialty and its associated model probability.

**Live Application:** [Open Clinical NLP Specialty Classifier](https://cautious-system-7vj6r6q6w7q62rv9p-8501.app.github.dev/)

**Deployment Note:** This is a GitHub Codespaces forwarded-port preview. The application link may only be accessible while the Codespace and Streamlit server are running and the port is shared with the appropriate access setting.

The overall objective is to demonstrate how clinical text can be transformed into machine-readable features, analyzed through machine learning, evaluated systematically, and integrated into an interactive NLP application.

## 2. Research Question

**Can Natural Language Processing and Machine Learning classify clinical notes into their corresponding medical specialties using only the text contained within the notes, and how does a traditional TF-IDF representation compare with pretrained ClinicalBERT contextual representations for this classification task?**

## 3. Project Objectives

The project has five primary objectives:

1. Develop a reproducible clinical text preprocessing pipeline to prepare unstructured medical transcription documents for machine learning.
2. Investigate the distribution of medical specialties and examine class imbalance within the dataset.
3. Develop and compare traditional machine learning models using TF-IDF representations and a transformer-based approach using ClinicalBERT contextual embeddings.
4. Evaluate model performance using multiple classification metrics, emphasizing Macro F1-score to account for differences in specialty representation.
5. Integrate the selected model into an interactive Streamlit application that demonstrates the practical implementation of the trained NLP pipeline.

## 4. Dataset and Research Scope

The project uses the Medical Transcriptions (mtsamples) dataset.

The dataset contains clinical transcription documents associated with different medical specialties. The classification task uses the text contained within each document to predict its corresponding specialty.

The dataset was cleaned to produce a working collection of **4,964 clinical transcription documents** across **40 medical specialties**.

The research focuses on text-based specialty classification rather than diagnosis prediction, treatment recommendations, or automated clinical decision-making.

## 5. End-to-End Clinical NLP Workflow

The project follows a structured machine learning workflow:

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

The TF-IDF vectorizer uses a maximum of 5,000 features to represent the clinical text for conventional machine learning algorithms.

### Phase 5: Machine Learning Model Development

The following model configurations were evaluated:

- TF-IDF + Logistic Regression
- TF-IDF + Multinomial Naive Bayes
- TF-IDF + Balanced Logistic Regression
- TF-IDF + Tuned Balanced Logistic Regression

The experiments examine classifier selection, class imbalance handling, and hyperparameter optimization.

### Phase 6: Transformer-Based NLP

Pretrained ClinicalBERT contextual embeddings were generated to investigate whether contextual language representations improve medical specialty classification.

The extracted embeddings were used as input features for Logistic Regression.

ClinicalBERT was evaluated as a frozen pretrained feature extractor rather than being fine-tuned end-to-end for the classification task.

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

Following model evaluation, TF-IDF + Balanced Logistic Regression was selected as the final model.

The trained model and its associated TF-IDF vectorizer were serialized using joblib to support reuse within the application without requiring model retraining each time the application starts.

### Phase 9: Streamlit Application Development

The selected machine learning model was integrated into a Streamlit application.

The application connects the clinical text preprocessing function, TF-IDF feature transformation, and trained Logistic Regression classifier into a single prediction workflow.

The current application allows users to:

- Enter clinical text through an interactive text input.
- Process the text using the project's preprocessing pipeline.
- Transform the processed text into TF-IDF features.
- Generate a predicted medical specialty.
- Display the predicted class probability.
- Access the running application through its [live preview](https://cautious-system-7vj6r6q6w7q62rv9p-8501.app.github.dev/).

Additional planned application functionality includes displaying the top three predicted specialties, improving model interpretation, and expanding the application interface.

### Phase 10: Deployment and Application Engineering

The final development stage focuses on preparing the application for online deployment and improving its reliability.

Planned engineering considerations include:

- Dependency and environment management.
- Model artifact management.
- Application performance and model loading.
- Input validation and error handling.
- Reproducibility and documentation.
- Cloud deployment.

## 6. Model Performance and Experimental Findings

The experiments produced the following held-out test results:

| Model | Macro F1-score | Macro Recall |
|---|---:|---:|
| TF-IDF + Balanced Logistic Regression | **39.59%** | Not reported here |
| TF-IDF + Multinomial Naive Bayes | 39.13% | **61.80%** |
| ClinicalBERT Embeddings + Logistic Regression | 22.40% | Not reported here |

The balanced Logistic Regression model achieved the highest reported Macro F1-score and was selected as the final model.

Multinomial Naive Bayes achieved the highest reported Macro Recall, demonstrating a different performance tradeoff between the evaluated classifiers.

Hyperparameter tuning of Logistic Regression was performed using stratified cross-validation. The tuned configuration produced the same held-out test performance as its corresponding untuned configuration, indicating that additional optimization did not produce a measurable improvement in this experiment.

The ClinicalBERT embedding approach did not outperform the selected TF-IDF-based model. This result reflects the specific dataset, preprocessing, feature extraction, and classification configurations evaluated in this study; it does not establish that traditional NLP will generally outperform transformer-based methods.

## 7. Final Model Selection

TF-IDF + Balanced Logistic Regression was selected based on its superior Macro F1-score among the evaluated configurations.

The use of class weighting was intended to address the dataset's imbalanced specialty distribution and improve the model's consideration of less-represented specialties.

The selected model provides the prediction engine for the Streamlit application.

## 8. Application Architecture

The Streamlit application follows a modular prediction architecture:

**Clinical Text Input → Text Preprocessing → TF-IDF Transformation → Logistic Regression Prediction → Prediction Results**

The application uses the following components:

- `app.py`: Streamlit application interface and prediction workflow.
- `preprocessing.py`: Clinical text preprocessing functions.
- `tfidf_vectorizer.pkl`: Serialized TF-IDF feature transformer.
- `tfidf_logistic_regression.pkl`: Serialized selected classification model.

The separation of preprocessing, model artifacts, and application logic supports a more organized and maintainable project structure.

## 9. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| NLP preprocessing | NLTK |
| Traditional NLP | Scikit-learn TF-IDF |
| Transformer-based NLP | ClinicalBERT |
| Machine learning | Logistic Regression, Multinomial Naive Bayes |
| Model evaluation | Scikit-learn |
| Model serialization | Joblib |
| Application development | Streamlit |
| Development environment | GitHub Codespaces |
| Version control | Git and GitHub |

## 10. Healthcare Applications and Research Considerations

Automated medical specialty classification may have potential applications in healthcare data organization, clinical document analysis, research data preparation, and the organization of unstructured clinical documentation.

This project demonstrates a research-oriented approach to extracting classification information from clinical text.

However, the model's performance indicates that specialty classification remains challenging, particularly when medical specialties have limited representation in the dataset.

The model is an experimental research prototype and is not intended for clinical diagnosis, treatment recommendations, autonomous clinical decision-making, or direct use in patient care.

Clinical validation, external dataset evaluation, bias assessment, and further model development would be necessary before considering real-world healthcare implementation.

Only fictional or appropriately de-identified clinical text should be used when demonstrating the application.

## 11. Project Significance

This project demonstrates the integration of clinical text processing, traditional machine learning, transformer-based NLP, statistical model evaluation, and application development within a single healthcare-focused data science workflow.

It provides practical experience in developing reproducible NLP pipelines, investigating classification performance, evaluating alternative text representations, managing trained model artifacts, and integrating machine learning models into an interactive application.

The project also demonstrates how a research question can be translated into a complete computational workflow, from dataset preparation and experimentation to model selection and application development.

## 12. Project Status

**Research and model development:** Completed

**Model comparison and selection:** Completed

**Model serialization:** Completed

**Streamlit application:** Initial working version completed; additional features and interface improvements in progress.

**Live application preview:** [Open the Streamlit application](https://cautious-system-7vj6r6q6w7q62rv9p-8501.app.github.dev/) (GitHub Codespaces preview; availability depends on the Codespace being active).

**Permanent cloud deployment:** Planned.

---

**Author:** Davonta Carruth  
**GitHub:** https://github.com/DavontaData/Clinical-NLP-Specialty-Classifier
