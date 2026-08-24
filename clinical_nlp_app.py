import streamlit as st
import torch
import joblib
import numpy as np
import pandas as pd

from transformers import AutoTokenizer, AutoModel


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Medical Specialty Classification",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# Load TF-IDF + Tuned Balanced Logistic Regression
# ============================================================

@st.cache_resource
def load_tfidf_model():

    tfidf = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    model = joblib.load(
        "models/tuned_balanced_logistic_regression.pkl"
    )

    return tfidf, model


# TF-IDF is lightweight enough to load at startup.
tfidf, tfidf_model = load_tfidf_model()


# ============================================================
# Load ClinicalBERT ONLY WHEN SELECTED
# ============================================================

@st.cache_resource
def load_clinicalbert():

    model_name = "emilyalsentzer/Bio_ClinicalBERT"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    clinicalbert = AutoModel.from_pretrained(
        model_name
    )

    clinicalbert.eval()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    clinicalbert.to(device)

    return tokenizer, clinicalbert, device


# IMPORTANT:
# ClinicalBERT is NOT loaded here.
# It will only load when the user selects it.


# ============================================================
# Load ClinicalBERT Classifier
# ============================================================

@st.cache_resource
def load_clinicalbert_classifier():

    classifier = joblib.load(
        "models/clinicalbert_classifier.pkl"
    )

    label_encoder = joblib.load(
        "models/clinicalbert_label_encoder.pkl"
    )

    return classifier, label_encoder


# IMPORTANT:
# ClinicalBERT classifier is also NOT loaded here.
# It loads only when ClinicalBERT is selected.


# ============================================================
# Specialty Name Cleanup
# ============================================================

specialty_names = {

    "Consult - History and Phy.":
        "Clinical Consultation",

    "Cardiovascular / Pulmonary":
        "Cardiovascular & Pulmonary",

    "Orthopedic":
        "Orthopedics"
}


def clean_specialty(name):

    return specialty_names.get(
        name,
        name
    )


# ============================================================
# ClinicalBERT Embedding Generator
# ============================================================

def generate_embedding(
    text,
    tokenizer,
    clinicalbert,
    device
):

    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = clinicalbert(
            **inputs
        )

    embedding = (
        outputs.last_hidden_state[:, 0, :]
        .cpu()
        .numpy()
    )

    return embedding


# ============================================================
# Sidebar
# ============================================================

st.sidebar.title(
    "🏥 Clinical NLP Project"
)

st.sidebar.markdown(
"""
## Project

**Clinical Note Specialty Classification**

### Dataset

Medical Transcriptions Dataset

- 4,964 clinical notes
- 40 medical specialties

### Models

**TF-IDF + Tuned Balanced Logistic Regression**

Traditional NLP model using TF-IDF representations
with class-balanced Logistic Regression.

**Bio_ClinicalBERT + Logistic Regression**

Transformer-based model using contextual clinical
embeddings.

### Technologies

- Python
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Streamlit

### Deployment

☁️ Azure App Service

Future development:

🔗 FHIR / EHR Integration

🏥 Healthcare NLP Automation
"""
)


# ============================================================
# Main Page
# ============================================================

st.title(
    "🏥 Clinical NLP Medical Specialty Classification"
)

st.caption(
    "ClinicalBERT is loaded only when its model is selected."
)

st.write(
"""
This application demonstrates how Natural Language
Processing can classify unstructured clinical notes
into medical specialties using both traditional
machine learning and transformer-based approaches.
"""
)

st.warning(
"""
⚠️ Educational AI prototype only.

This system is not intended for clinical diagnosis,
medical decision-making, or patient care.
"""
)


# ============================================================
# Model Selection
# ============================================================

model_choice = st.selectbox(
    "Select NLP Model",
    [
        "TF-IDF + Tuned Balanced Logistic Regression",
        "ClinicalBERT + Logistic Regression"
    ],
    help=(
        "ClinicalBERT is loaded only when selected "
        "to reduce memory usage."
    )
)


# ============================================================
# Example Clinical Notes
# ============================================================

examples = {

    "Cardiology": """
Patient presents with chest pain,
shortness of breath, and history of
coronary artery disease.
Cardiac evaluation performed.
""",

    "Neurology": """
Patient reports seizures and headaches.
Neurological examination performed.
MRI brain ordered.
""",

    "Gastroenterology": """
Patient presents with abdominal pain.
History of gastrointestinal symptoms.
Endoscopy performed.
"""
}


example_choice = st.selectbox(
    "Choose an Example Clinical Note",
    list(examples.keys())
)


clinical_note = st.text_area(
    "Clinical Note",
    value=examples[example_choice],
    height=250
)


# ============================================================
# Prediction
# ============================================================

if st.button("🔍 Analyze Clinical Note"):

    if clinical_note.strip():

        # ----------------------------------------------------
        # TF-IDF Model
        # ----------------------------------------------------

        if model_choice == (
            "TF-IDF + Tuned Balanced Logistic Regression"
        ):

            features = tfidf.transform(
                [clinical_note]
            )

            probabilities = tfidf_model.predict_proba(
                features
            )[0]

            classes = tfidf_model.classes_

            results = pd.DataFrame({

                "Specialty": classes,

                "Probability": probabilities

            })

            pipeline = """
Clinical Note

↓

TF-IDF Vectorization

↓

Tuned Balanced Logistic Regression

↓

Medical Specialty Prediction
"""

            model_name = (
                "TF-IDF + Tuned Balanced Logistic Regression"
            )

            performance_f1 = "39.59%"

            performance_accuracy = "34.24%"


        # ----------------------------------------------------
        # ClinicalBERT Model
        # ----------------------------------------------------

        else:

            # ClinicalBERT is loaded ONLY when selected.
            # This prevents the large transformer model
            # from consuming memory during normal startup.

            with st.spinner(
                "Loading Bio_ClinicalBERT..."
            ):

                tokenizer, clinicalbert, device = (
                    load_clinicalbert()
                )

                clinicalbert_model, label_encoder = (
                    load_clinicalbert_classifier()
                )

            embedding = generate_embedding(
                clinical_note,
                tokenizer,
                clinicalbert,
                device
            )

            probabilities = (
                clinicalbert_model.predict_proba(
                    embedding
                )[0]
            )

            classes = label_encoder.inverse_transform(
                np.arange(len(probabilities))
            )

            results = pd.DataFrame({

                "Specialty": classes,

                "Probability": probabilities

            })

            pipeline = """
Clinical Note

↓

Bio_ClinicalBERT

↓

768-Dimensional Contextual Embedding

↓

Logistic Regression

↓

Medical Specialty Prediction
"""

            model_name = (
                "ClinicalBERT + Logistic Regression"
            )

            performance_f1 = "9.19%"

            performance_accuracy = "19.3%"


        # ----------------------------------------------------
        # Sort Predictions
        # ----------------------------------------------------

        results = results.sort_values(
            "Probability",
            ascending=False
        )

        top_prediction = results.iloc[0]

        prediction = clean_specialty(
            top_prediction["Specialty"]
        )

        confidence = top_prediction["Probability"]


        # ====================================================
        # Prediction Results
        # ====================================================

        st.success(
            f"🏥 Predicted Specialty: {prediction}"
        )

        st.info(
            f"Model: {model_name}  |  "
            f"Confidence: {confidence:.2%}"
        )

        st.caption(
"""
Confidence represents the model's probability estimate,
not clinical certainty. Predictions should be reviewed
by qualified healthcare professionals.
"""
        )


        st.divider()


        # ====================================================
        # Top 3 Predictions
        # ====================================================

        st.subheader(
            "Top 3 Possible Specialties"
        )

        for _, row in results.head(3).iterrows():

            specialty = clean_specialty(
                row["Specialty"]
            )

            probability = row["Probability"]

            st.write(
                f"**{specialty}**"
            )

            st.progress(
                float(probability)
            )

            st.write(
                f"Probability: {probability:.2%}"
            )


        st.divider()


        # ====================================================
        # Model Performance
        # ====================================================

        st.subheader(
            "Model Performance"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Test Accuracy",
                performance_accuracy
            )

        with col2:

            st.metric(
                "Macro F1",
                performance_f1
            )


        st.caption(
"""
Performance reflects the current experimental evaluation
on the Medical Transcriptions Dataset. Results are affected
by class imbalance and the number of medical specialty
categories.
"""
        )


        st.divider()


        # ====================================================
        # Model Comparison
        # ====================================================

        st.subheader(
            "Traditional NLP vs Transformer NLP"
        )

        comparison = pd.DataFrame({

            "Model": [

                "TF-IDF + Tuned Balanced Logistic Regression",

                "ClinicalBERT + Logistic Regression"

            ],

            "Representation": [

                "TF-IDF word-frequency features",

                "Contextual clinical embeddings"

            ],

            "Macro F1": [

                "39.59%",

                "9.19%"

            ],

            "Accuracy": [

                "34.24%",

                "19.3%"

            ]

        })

        st.table(
            comparison
        )


        st.divider()


        # ====================================================
        # Clinical NLP Pipeline
        # ====================================================

        st.subheader(
            "Clinical NLP Pipeline"
        )

        st.write(
            pipeline
        )


        st.divider()


        # ====================================================
        # Healthcare Applications
        # ====================================================

        st.subheader(
            "Potential Healthcare Applications"
        )

        st.write(
"""
- Clinical document routing
- Medical information organization
- Clinical document retrieval
- Medical coding workflow support
- Healthcare analytics
- Clinical NLP research
"""
        )


    else:

        st.warning(
            "Please enter a clinical note."
        )