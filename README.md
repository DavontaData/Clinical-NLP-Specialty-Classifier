# Clinical NLP Specialty Classifier

## Automated Medical Specialty Classification from Unstructured Clinical Notes

**Python | Pandas | NumPy | NLTK | Scikit-learn | TF-IDF | Logistic Regression | Naive Bayes | Bio_ClinicalBERT | PyTorch | Hugging Face Transformers | Streamlit | GitHub Actions | Azure**

> **Project Status:** End-to-end Clinical NLP pipeline completed. The Streamlit application is deployed through Microsoft Azure App Service with GitHub Actions CI/CD.

---

## 🚀 Live Application

### Clinical NLP Specialty Classifier

**[🚀 Launch the Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-bke3ftb2eegbc5bm.canadacentral-01.azurewebsites.net/)**

The deployed application allows users to submit clinical text and receive a predicted medical specialty using the trained NLP classification pipeline.

---

## 💻 GitHub Repository

**[Clinical-NLP-Specialty-Classifier](https://github.com/DavontaData/Clinical-NLP-Specialty-Classifier)**

---

# Project Overview

Healthcare organizations generate large amounts of unstructured clinical documentation, including:

- Medical transcriptions
- Consultation notes
- Discharge summaries
- Operative reports
- Specialty-specific documentation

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
```

---

# Project Objective

The primary objective is to determine how effectively unstructured clinical documentation can be classified into medical specialties using machine learning and clinical language representations.

The project specifically compares:

### Traditional NLP

**TF-IDF → Classical Machine Learning**

against:

### Transformer-Based Clinical NLP

**Bio_ClinicalBERT → Contextual Embeddings → Logistic Regression**

### Research Question

> How does a traditional TF-IDF-based clinical NLP pipeline compare with pretrained Bio_ClinicalBERT representations for classifying medical transcription documents by medical specialty?

---

# Dataset

The project uses the **Medical Transcriptions Dataset (MTSamples)**.

The original dataset contained:

- **4,999 clinical records**
- **6 variables**
- Clinical transcription text
- Medical specialty labels
- Document descriptions and metadata

The primary variables used for modeling were:

- `transcription` — clinical note text
- `medical_specialty` — target medical specialty

## Initial Data Quality Findings

The initial dataset contained:

- **33 missing transcription values**
- **1,068 missing keyword values**

Because the transcription field is the primary NLP input, records without clinical text were removed.

Duplicate clinical documents were also checked using:

```text
transcription + medical_specialty
```

After cleaning, the resulting dataset contained approximately **4,964 usable clinical documents** across **40 medical specialties**.

---

# Medical Specialty Classification

The target variable contains **40 medical specialties**:

1. Allergy / Immunology
2. Autopsy
3. Bariatrics
4. Cardiovascular / Pulmonary
5. Chiropractic
6. Consult - History and Phy.
7. Cosmetic / Plastic Surgery
8. Dentistry
9. Dermatology
10. Diets and Nutritions
11. Discharge Summary
12. ENT - Otolaryngology
13. Emergency Room Reports
14. Endocrinology
15. Gastroenterology
16. General Medicine
17. Hematology - Oncology
18. Hospice - Palliative Care
19. IME-QME-Work Comp etc.
20. Lab Medicine - Pathology
21. Letters
22. Nephrology
23. Neurology
24. Neurosurgery
25. Obstetrics / Gynecology
26. Office Notes
27. Ophthalmology
28. Orthopedic
29. Pain Management
30. Pediatrics - Neonatal
31. Physical Medicine - Rehab
32. Podiatry
33. Psychiatry / Psychology
34. Radiology
35. Rheumatology
36. SOAP / Chart / Progress Notes
37. Sleep Medicine
38. Speech - Language
39. Surgery
40. Urology

---

# Data Cleaning

The clinical dataset was cleaned before NLP modeling.

### Cleaning Steps

- Removed duplicate clinical documents
- Removed records missing clinical transcription text
- Removed records missing medical specialty labels
- Removed columns not required for modeling
- Retained `transcription` and `medical_specialty` as the core modeling fields

The cleaned dataset was saved as:

```text
mtsamples_clean.csv
```

---

# Clinical Text Preprocessing

Clinical notes were transformed into a standardized representation before feature engineering.

The preprocessing pipeline included:

1. Lowercasing
2. Punctuation and special-character removal
3. Extra-whitespace normalization
4. Tokenization
5. Stop-word removal
6. Lemmatization
7. Reconstruction of cleaned clinical text

### Processing Pipeline

```text
Raw Clinical Note
        ↓
Lowercase
        ↓
Remove Punctuation
        ↓
Normalize Whitespace
        ↓
Tokenization
        ↓
Stop-Word Removal
        ↓
Lemmatization
        ↓
Clean Clinical Text
```

The preprocessing pipeline was designed to reduce textual noise while retaining clinically meaningful vocabulary.

---

# Exploratory Text Analysis

Before modeling, the project examined characteristics of the clinical documentation.

Exploratory analysis included:

- Clinical note word counts
- Distribution of document lengths
- Frequently occurring words
- Medical specialty frequency
- Differences in documentation volume across specialties

The specialty distribution showed substantial **class imbalance**.

Several specialties contained substantially more documents than others.

This imbalance became an important consideration when selecting evaluation metrics and developing the final model.

---

# Train/Test Strategy

The dataset was divided using an **80/20 stratified train/test split**.

Stratification was used to preserve the medical-specialty distribution between training and testing data.

The ClinicalBERT experiment used the same train/test structure to support a fair comparison between traditional and transformer-based approaches.

---

# Traditional NLP

## TF-IDF Feature Engineering

The first modeling approach used **Term Frequency-Inverse Document Frequency (TF-IDF)** to transform cleaned clinical notes into numerical feature vectors.

TF-IDF represents the importance of words based on their frequency within documents and their relative frequency across the corpus.

The project used:

```text
max_features = 5000
```

The TF-IDF vectorizer was fitted on the training data and then used to transform the held-out test data.

This prevents information from the test set from influencing the learned vocabulary representation.

---

# Classical Machine Learning Models

Three primary traditional NLP configurations were evaluated:

1. TF-IDF + Logistic Regression
2. TF-IDF + Multinomial Naive Bayes
3. TF-IDF + Balanced Logistic Regression

The balanced Logistic Regression model used:

```python
class_weight="balanced"
```

This increases the influence of underrepresented specialty classes during training.

---

# Baseline Logistic Regression

The baseline Logistic Regression model provided the initial benchmark for the classification task.

### Baseline Performance

| Metric | Result |
|---|---:|
| Accuracy | 26.18% |
| Macro Precision | 12.45% |
| Macro Recall | 8.95% |
| Macro F1 | 9.34% |
| Weighted F1 | 22.64% |

The baseline demonstrated substantial variation in performance across medical specialties.

---

# Naive Bayes

Multinomial Naive Bayes was evaluated as an alternative traditional classifier using the same TF-IDF representation.

### Performance

| Metric | Result |
|---|---:|
| Accuracy | **35.85%** |
| Macro Precision | 6.90% |
| Macro Recall | 7.51% |
| Macro F1 | 6.15% |
| Weighted F1 | 25.23% |

Naive Bayes produced the highest overall accuracy among the evaluated models.

However, its Macro F1 was substantially lower.

This demonstrates that higher overall accuracy did not translate into balanced performance across medical specialties.

---

# Class-Balanced Logistic Regression

Because class imbalance was a major issue, Logistic Regression was retrained using:

```python
class_weight="balanced"
```

This approach gives additional weight to underrepresented specialty classes.

### Performance

| Metric | Result |
|---|---:|
| Accuracy | 34.24% |
| Macro Precision | **34.78%** |
| Macro Recall | **53.91%** |
| Macro F1 | **39.59%** |
| Weighted F1 | **30.19%** |

Balanced Logistic Regression substantially improved class-level performance compared with the original Logistic Regression baseline.

---

# Why Macro F1 Was Prioritized

Accuracy alone can be misleading in an imbalanced multi-class classification problem.

A model can achieve relatively high accuracy by performing well on the largest specialties while performing poorly on smaller specialties.

**Macro F1** calculates F1 independently for each specialty and then gives each specialty equal weight.

Therefore, Macro F1 was prioritized because the goal was to evaluate whether the classifier performed across the full range of medical specialties rather than primarily on the largest classes.

---

# Hyperparameter Tuning

The Balanced Logistic Regression model was selected for additional optimization because it produced the strongest Macro F1 performance among the initial classical NLP models.

A **5-fold stratified cross-validation** strategy was used.

### Best Hyperparameters

```text
C = 1
solver = lbfgs
```

The best cross-validation Macro F1 was approximately:

```text
38.63%
```

The tuned model produced the same held-out test-set performance as the original Balanced Logistic Regression model:

```text
Macro F1 = 39.59%
```

This demonstrated that additional hyperparameter optimization did not produce a measurable improvement in generalization for the current dataset and feature representation.

---

# ClinicalBERT

## Transformer-Based Clinical NLP

The project was extended using **Bio_ClinicalBERT** to investigate whether contextual clinical language representations could improve specialty classification.

Model:

```text
emilyalsentzer/Bio_ClinicalBERT
```

ClinicalBERT was loaded using:

- Hugging Face Transformers
- PyTorch
- GPU acceleration in Google Colab during embedding generation

Unlike TF-IDF, which primarily represents statistical word importance, ClinicalBERT produces contextual representations that incorporate information from surrounding words.

---

# ClinicalBERT Architecture

ClinicalBERT does not perform the final classification by itself in this project.

Instead, it generates contextual document representations.

```text
Clinical Note
      ↓
ClinicalBERT Tokenizer
      ↓
Bio_ClinicalBERT
      ↓
[CLS] Hidden-State Representation
      ↓
768-Dimensional Embedding
      ↓
Logistic Regression
      ↓
Medical Specialty
```

The maximum sequence length was:

```text
256 tokens
```

Each clinical note was represented using a:

```text
768-dimensional [CLS] embedding
```

Training and testing embeddings were generated separately to preserve the train/test separation.

### Embedding Dimensions

```text
Training embeddings: (3971, 768)
Testing embeddings:  (993, 768)
```

---

# ClinicalBERT Classification

A Logistic Regression classifier was trained on the ClinicalBERT embeddings.

The downstream classifier used:

```python
LogisticRegression(
    max_iter=1000,
    random_state=42
)
```

The medical-specialty labels were converted to numerical values using Scikit-learn's `LabelEncoder`.

The fitted label encoder was saved for deployment so that predicted class numbers can be converted back into medical specialty names.

---

# ClinicalBERT Results

| Metric | Result |
|---|---:|
| Accuracy | 19.23% |
| Macro Precision | 9.79% |
| Macro Recall | 8.98% |
| Macro F1 | 9.19% |
| Weighted F1 | 18.52% |

The ClinicalBERT configuration performed relatively better for several specialties, including:

- Pain Management
- Discharge Summary
- Neurology
- Surgery

However, many smaller specialties received zero precision, recall, and F1 scores.

The ClinicalBERT + Logistic Regression configuration achieved a **Macro F1 of 9.19%**, which did not outperform the traditional approaches in this experiment.

Importantly, this does **not** mean ClinicalBERT is inherently inferior to TF-IDF.

The experiment used **pretrained frozen ClinicalBERT embeddings followed by Logistic Regression**, rather than fine-tuning ClinicalBERT directly for the classification task.

---

# Final Model Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF Logistic Regression | 26.18% | 12.45% | 8.95% | 9.34% | 22.64% |
| TF-IDF Naive Bayes | **35.85%** | 6.90% | 7.51% | 6.15% | 25.23% |
| **TF-IDF Balanced Logistic Regression** | 34.24% | **34.78%** | **53.91%** | **39.59%** | **30.19%** |
| TF-IDF Tuned Balanced Logistic Regression | 34.24% | 34.78% | 53.91% | **39.59%** | **30.19%** |
| ClinicalBERT Logistic Regression | 19.23% | 9.79% | 8.98% | 9.19% | 18.52% |

---

# Final Model Selection

The primary model-selection metric was **Macro F1** because of the substantial imbalance among medical specialties.

## Selected Model

### TF-IDF + Balanced Logistic Regression

### Final Held-Out Test Performance

- **Accuracy:** 34.24%
- **Macro Precision:** 34.78%
- **Macro Recall:** 53.91%
- **Macro F1:** **39.59%**
- **Weighted F1:** 30.19%

Naive Bayes achieved the highest overall accuracy at **35.85%**, but its Macro F1 was only **6.15%**.

ClinicalBERT + Logistic Regression achieved a Macro F1 of **9.19%**.

Therefore, the **TF-IDF + Balanced Logistic Regression** configuration provided the strongest class-level performance in this experiment.

---

# Key Modeling Finding

The most important finding was:

> **A more advanced model representation did not automatically produce better classification performance.**

In this experiment:

```text
TF-IDF + Balanced Logistic Regression
Macro F1 = 39.59%

ClinicalBERT + Logistic Regression
Macro F1 = 9.19%
```

The ClinicalBERT experiment used **pretrained frozen embeddings followed by Logistic Regression** rather than fine-tuning ClinicalBERT directly for this specialty-classification task.

Therefore, these results should not be interpreted as evidence that ClinicalBERT is inherently inferior to TF-IDF.

Instead, they demonstrate the importance of:

- Model configuration
- Class imbalance
- Feature representation
- Downstream classifier selection
- Hyperparameter optimization
- Empirical model evaluation

---

# Model Interpretability

The Logistic Regression model allows examination of TF-IDF feature coefficients.

For one analyzed specialty, highly positive terms included:

- `allergy`
- `asthma`
- `allegra`
- `spray`
- `history`
- `nasal`
- `fever`
- `rhinitis`
- `sinusitis`
- `turbinate`

These terms were statistically associated with predictions for the selected specialty.

However, these coefficients represent **model associations rather than clinical causation or diagnostic evidence**.

---

# Error Analysis

The project identified several factors that contributed to classification errors.

## Class Imbalance

Some specialties contain very few training and testing documents, making reliable class-specific learning difficult.

## Overlapping Clinical Terminology

The same medical terms can occur across multiple specialties.

## Similar Clinical Content

Related specialties may document similar symptoms, diagnoses, procedures, and treatments.

## Limited Contextual Representation

TF-IDF represents term importance but does not fully capture:

- Word order
- Context
- Negation
- Deeper semantic relationships

## Documentation Variability

Clinical notes contain abbreviations, specialty-specific terminology, and differences in documentation style.

---

# Streamlit Application

The trained NLP pipeline was converted into an interactive **Streamlit application**.

The application allows users to submit clinical text and receive a predicted medical specialty.

The application integrates the modeling artifacts generated during the notebook workflow so that new clinical notes can be processed using the same learned representations and classification components.

## Application Workflow

```text
User Clinical Note
        ↓
Streamlit Interface
        ↓
Text Processing
        ↓
Model Representation
        ↓
Trained Classifier
        ↓
Predicted Medical Specialty
        ↓
Prediction Results
```

---

# Saved Deployment Artifacts

The application uses trained model artifacts stored in the `models/` directory.

```text
models/
├── tfidf_vectorizer.pkl
├── tuned_balanced_logistic_regression.pkl
├── clinicalbert_classifier.pkl
└── clinicalbert_label_encoder.pkl
```

### `tfidf_vectorizer.pkl`

Fitted TF-IDF vectorizer used to transform incoming clinical text into the feature representation expected by the traditional classifier.

### `tuned_balanced_logistic_regression.pkl`

Saved balanced Logistic Regression classifier used for the traditional NLP prediction pipeline.

### `clinicalbert_classifier.pkl`

Logistic Regression classifier trained on ClinicalBERT-generated embeddings.

### `clinicalbert_label_encoder.pkl`

Saved label encoder used to map numerical ClinicalBERT predictions back to medical specialty names.

---

# Cloud Deployment

The Streamlit application is deployed to **Microsoft Azure App Service**.

## Azure Application

```text
clinical-nlp-specialty-classifier
```

## Live Application

**[🚀 Launch the Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-bke3ftb2eegbc5bm.canadacentral-01.azurewebsites.net/)**

## GitHub Repository

```text
DavontaData/Clinical-NLP-Specialty-Classifier
```

The application is deployed using **GitHub Actions CI/CD**.

---

# Deployment Architecture

```text
GitHub Repository
        ↓
Push to main
        ↓
GitHub Actions
        ↓
Azure App Service
        ↓
Streamlit Application
        ↓
Public Web Application
```

The deployment demonstrates the transition from:

**Machine Learning Notebook → Serialized Models → Streamlit Application → GitHub → CI/CD → Azure Cloud**

---

# Azure Configuration

- **Platform:** Microsoft Azure App Service
- **Operating System:** Linux
- **Python:** 3.12
- **Deployment:** GitHub Actions
- **Source:** GitHub
- **Repository:** `DavontaData/Clinical-NLP-Specialty-Classifier`
- **Branch:** `main`
- **Region:** Canada Central
- **App Service Plan:** F1 Free
- **Application Insights:** Not enabled
- **Managed Identity:** User-assigned identity

---

# Reproducibility

The primary reproducibility configuration includes:

- **Random state:** `42`
- **Train/test split:** 80/20
- **Stratification:** Yes
- **TF-IDF maximum features:** 5,000
- **ClinicalBERT maximum sequence length:** 256
- **ClinicalBERT embedding size:** 768
- **Logistic Regression maximum iterations:** 1,000
- **Balanced Logistic Regression:** `class_weight="balanced"`
- **Hyperparameter tuning:** 5-fold stratified cross-validation

The TF-IDF vectorizer is fitted on training data and then applied to held-out testing data.

ClinicalBERT embeddings are generated separately for training and testing documents.

---

# Technologies

## Programming & Data

- Python
- Pandas
- NumPy
- Google Colab
- Jupyter Notebook

## NLP

- NLTK
- Tokenization
- Stop-word removal
- Lemmatization
- TF-IDF
- ClinicalBERT

## Machine Learning

- Scikit-learn
- Logistic Regression
- Multinomial Naive Bayes
- Class-balanced Logistic Regression
- Hyperparameter tuning
- Cross-validation

## Transformer / Deep Learning

- Hugging Face Transformers
- PyTorch
- Bio_ClinicalBERT

## Application & Deployment

- Streamlit
- Git
- GitHub
- GitHub Actions
- Microsoft Azure App Service
- Linux
- Python 3.12

---

# Project Structure

```text
Clinical-NLP-Specialty-Classifier/
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── tuned_balanced_logistic_regression.pkl
│   ├── clinicalbert_classifier.pkl
│   └── clinicalbert_label_encoder.pkl
│
├── clinical_nlp_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The exploratory/model-development notebook was maintained separately from the deployment repository so that the GitHub application repository remains focused on reproducible inference and deployment.

---

# Running the Application Locally

## 1. Clone the Repository

```bash
git clone https://github.com/DavontaData/Clinical-NLP-Specialty-Classifier.git
cd Clinical-NLP-Specialty-Classifier
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

## 3. Activate the Environment

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 5. Run Streamlit

```bash
python -m streamlit run clinical_nlp_app.py
```

The application will then be available through the local Streamlit URL displayed in the terminal.

---

# Potential Healthcare Applications

Clinical document classification could potentially support:

- Automated clinical document routing
- Medical coding and documentation workflows
- Clinical information retrieval
- Healthcare information management
- Organization of large volumes of clinical documentation
- Clinical workflow support

These applications would require extensive validation before real-world clinical implementation.

---

# Limitations

## Class Imbalance

The medical-specialty distribution is highly uneven, limiting performance for smaller specialty classes.

## Dataset Size

Some specialties contain relatively few clinical documents.

## Frozen ClinicalBERT Embeddings

The current ClinicalBERT approach uses pretrained embeddings followed by Logistic Regression rather than end-to-end transformer fine-tuning.

## Limited Clinical NLP Processing

The current pipeline does not implement advanced techniques such as:

- Named Entity Recognition
- Clinical concept normalization
- Clinical negation detection
- Section-aware processing
- Medical ontology mapping

## No External Clinical Validation

The models have not been externally validated on a separate contemporary clinical population.

## No Autonomous Clinical Decision-Making

The application predicts medical specialty labels and is not intended to diagnose patients or recommend treatment.

---

# Future Work

## Advanced Transformer Modeling

Future work could include:

- Fine-tuning ClinicalBERT directly for specialty classification
- Comparing BioBERT
- Comparing PubMedBERT
- Evaluating larger biomedical transformer architectures
- Comparing frozen embeddings against end-to-end fine-tuning

## Clinical NLP Enhancements

Future development could include:

- Named Entity Recognition
- Clinical negation detection
- Medical concept extraction
- Clinical terminology normalization
- Section-aware clinical text processing
- Medical ontology integration

## Model Development

Additional modeling work could include:

- More extensive class-imbalance strategies
- Oversampling and undersampling experiments
- Expanded TF-IDF n-gram experimentation
- Feature selection
- Additional machine-learning algorithms
- Deep-learning sequence models
- More extensive cross-validation
- Specialty-level error analysis
- Larger and more diverse clinical datasets

## Healthcare Integration

Future versions could explore:

- Clinical document routing
- Medical coding assistance
- Clinical information retrieval
- FHIR/EHR integration
- REST API deployment
- Healthcare workflow integration
- Monitoring and model drift detection

---

# Clinical Significance

This project demonstrates how Natural Language Processing can transform unstructured clinical documentation into structured predictions that may support healthcare information management.

The project also demonstrates an important healthcare AI principle:

> **Model complexity should be justified by empirical performance and the intended use case.**

In this experiment, class balancing substantially improved the performance of the traditional TF-IDF approach, while the frozen ClinicalBERT embedding configuration did not outperform the traditional models.

This reinforces the importance of:

- Careful data preparation
- Understanding class distributions
- Choosing appropriate evaluation metrics
- Comparing multiple modeling strategies
- Performing error analysis
- Validating models before clinical use

---

# What This Project Demonstrates

This project demonstrates an end-to-end transition from traditional NLP to transformer-based Clinical NLP and cloud deployment.

## Technical Lifecycle

```text
Clinical Dataset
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
Baseline Machine Learning
      ↓
Class-Imbalance Strategy
      ↓
Hyperparameter Tuning
      ↓
ClinicalBERT Embeddings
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
Public Clinical NLP Application
```

This project demonstrates capabilities across:

**Clinical NLP → Machine Learning → Transformer Models → Model Evaluation → Class Imbalance → Model Interpretability → Application Development → CI/CD → Cloud Deployment**

---

# Disclaimer

This project is an educational and portfolio-oriented Clinical NLP application.

The models are **not clinically validated**, are **not medical devices**, and should **not** be used for diagnosis, treatment recommendations, or autonomous clinical decision-making.

Any real-world healthcare deployment would require:

- External validation
- Evaluation on representative clinical populations
- Specialty-level performance assessment
- Clinical workflow testing
- Privacy and security controls
- Model monitoring
- Clinical oversight
- Appropriate governance and regulatory review

---

**Live Application:** [Clinical NLP Specialty Classifier](https://clinical-nlp-specialty-classifier-bke3ftb2eegbc5bm.canadacentral-01.azurewebsites.net/)