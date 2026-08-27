import streamlit as st
import joblib
import pandas as pd


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Medical Specialty Classification",
    page_icon="🏥",
    layout="wide"
)


# ============================================================
# Load Final TF-IDF + Balanced Logistic Regression Model
# ============================================================

@st.cache_resource
def load_model():

    tfidf = joblib.load(
        "tfidf_vectorizer.pkl"
    )

    model = joblib.load(
        "tfidf_balanced_logistic_regression.pkl"
    )

    return tfidf, model


tfidf, model = load_model()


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

### Final Model

**TF-IDF + Balanced Logistic Regression**

Traditional NLP classification model using TF-IDF
representations with class-balanced Logistic Regression.

### Technologies

- Python
- Scikit-learn
- Pandas
- NumPy
- TF-IDF
- Logistic Regression
- Streamlit

### Model Performance

**Accuracy:** 34.24%

**Macro F1:** 39.59%

### Deployment

☁️ Streamlit

### Future Development

🔗 FHIR / EHR Integration

🏥 Healthcare NLP Automation

🤖 Transformer Fine-Tuning
"""
)


# ============================================================
# Main Page
# ============================================================

st.title(
    "🏥 Clinical NLP Medical Specialty Classification"
)

st.caption(
    "TF-IDF + Balanced Logistic Regression"
)

st.write(
"""
This application demonstrates how Natural Language Processing
can classify unstructured clinical notes into medical specialties
using a class-balanced machine learning model.
"""
)


# ============================================================
# Educational Disclaimer
# ============================================================

st.warning(
"""
⚠️ Educational AI prototype only.

This system is not intended for clinical diagnosis,
medical decision-making, or patient care.
"""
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


# ============================================================
# Clinical Note Input
# ============================================================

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
        # Transform Clinical Note Using Saved TF-IDF Vectorizer
        # ----------------------------------------------------

        features = tfidf.transform(
            [clinical_note]
        )


        # ----------------------------------------------------
        # Generate Prediction Probabilities
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            features
        )[0]

        classes = model.classes_


        # ----------------------------------------------------
        # Create Prediction Results
        # ----------------------------------------------------

        results = pd.DataFrame({

            "Specialty": classes,

            "Probability": probabilities

        })


        results = results.sort_values(
            "Probability",
            ascending=False
        )


        # ----------------------------------------------------
        # Top Prediction
        # ----------------------------------------------------

        top_prediction = results.iloc[0]

        prediction = clean_specialty(
            top_prediction["Specialty"]
        )

        confidence = top_prediction["Probability"]


        # ----------------------------------------------------
        # Pipeline Description
        # ----------------------------------------------------

        pipeline = """
Clinical Note

↓

TF-IDF Vectorization

↓

Balanced Logistic Regression

↓

Medical Specialty Prediction
"""


        # ====================================================
        # Prediction Results
        # ====================================================

        st.success(
            f"🏥 Predicted Specialty: {prediction}"
        )

        st.info(
            f"Model: TF-IDF + Balanced Logistic Regression  |  "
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
            "Final Model Performance"
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "Test Accuracy",
                "34.24%"
            )


        with col2:

            st.metric(
                "Macro F1",
                "39.59%"
            )


        st.caption(
"""
Performance reflects the held-out test-set evaluation
on the Medical Transcriptions Dataset.

Macro F1 was emphasized as the primary model-selection
metric because of substantial class imbalance across
medical specialties.
"""
        )


        st.divider()


        # ====================================================
        # Model Selection
        # ====================================================

        st.subheader(
            "Why This Model Was Selected"
        )


        st.write(
"""
TF-IDF + Balanced Logistic Regression was selected as the
final model because it achieved the strongest Macro F1-score
among the evaluated approaches.

The model achieved a Macro F1-score of 39.59%, providing the
strongest overall balance between precision and recall across
the medical specialty classes.

Multinomial Naive Bayes achieved a Macro F1-score of 39.13%,
while the ClinicalBERT + Logistic Regression approach achieved
a Macro F1-score of 22.40%.

The ClinicalBERT experiment used pretrained frozen embeddings
rather than fine-tuning the transformer specifically for this
classification task.
"""
        )


        st.divider()


        # ====================================================
        # Clinical NLP Pipeline
        # ====================================================

        st.subheader(
            "Clinical NLP Pipeline"
        )


        st.code(
            pipeline,
            language="text"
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
