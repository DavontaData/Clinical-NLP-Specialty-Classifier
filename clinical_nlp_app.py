import streamlit as st
import joblib
import pandas as pd
import numpy as np


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Specialty Classifier",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 1.5rem;
    }

    .prediction-box {
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #d1d5db;
        background-color: #f8fafc;
        margin-bottom: 1rem;
    }

    .prediction-label {
        font-size: 0.9rem;
        color: #6b7280;
        margin-bottom: 0.3rem;
    }

    .prediction-value {
        font-size: 1.8rem;
        font-weight: 700;
    }

    .section-header {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 0.8rem;
    }

    .metric-card {
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #e5e7eb;
        background-color: #ffffff;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL LOADING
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


try:

    tfidf, model = load_model()

    model_loaded = True

except Exception as e:

    model_loaded = False

    st.error(
        "The machine-learning model could not be loaded."
    )

    st.info(
        "Verify that tfidf_vectorizer.pkl and "
        "tfidf_balanced_logistic_regression.pkl "
        "are present in the repository."
    )

    st.stop()


# ============================================================
# SPECIALTY NAME CLEANUP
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
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🏥 Clinical NLP")

    st.caption(
        "Medical Specialty Classification"
    )

    st.divider()

    st.subheader("Project")

    st.write(
        """
        An end-to-end Clinical NLP machine-learning
        application designed to classify unstructured
        clinical transcription notes by medical specialty.
        """
    )

    st.subheader("Dataset")

    st.write(
        """
        **Medical Transcriptions Dataset**

        • 4,964 clinical notes  
        • 40 medical specialties
        """
    )

    st.subheader("Final Model")

    st.write(
        """
        **TF-IDF + Balanced Logistic Regression**
        """
    )

    st.caption(
        """
        TF-IDF converts clinical text into numerical
        features, while class-balanced Logistic Regression
        performs multi-class specialty classification.
        """
    )

    st.subheader("Performance")

    st.metric(
        "Accuracy",
        "34.24%"
    )

    st.metric(
        "Macro F1",
        "39.59%"
    )

    st.divider()

    st.subheader("Technologies")

    st.write(
        """
        • Python  
        • Pandas  
        • NumPy  
        • NLTK  
        • Scikit-learn  
        • TF-IDF  
        • Logistic Regression  
        • Streamlit
        """
    )

    st.divider()

    st.caption(
        "Clinical NLP research and portfolio application"
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🏥 Clinical NLP Medical Specialty Classifier'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Automated classification of unstructured clinical notes '
    'using TF-IDF and class-balanced Logistic Regression.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# PROJECT OVERVIEW
# ============================================================

with st.expander(
    "ℹ️ About This Application",
    expanded=False
):

    st.write(
        """
        This application demonstrates an end-to-end Clinical
        Natural Language Processing workflow for classifying
        medical transcription notes into their corresponding
        medical specialties.

        Multiple approaches were evaluated during model
        development, including TF-IDF with Logistic Regression,
        Multinomial Naive Bayes, class-balanced Logistic
        Regression, tuned Logistic Regression, and pretrained
        ClinicalBERT embeddings.

        The deployed application uses the selected
        **TF-IDF + Balanced Logistic Regression** model.
        """
    )


# ============================================================
# DISCLAIMER
# ============================================================

st.warning(
    """
    ⚠️ **Educational and research prototype**

    This application is not intended for diagnosis,
    treatment recommendations, clinical decision-making,
    or autonomous patient care. Predictions should not
    be interpreted as clinical conclusions.
    """
)


# ============================================================
# INPUT SECTION
# ============================================================

st.markdown(
    '<div class="section-header">'
    '📝 Clinical Note Analysis'
    '</div>',
    unsafe_allow_html=True
)


examples = {

    "Cardiology": """
Patient presents with chest pain, shortness of breath,
and a history of coronary artery disease. Cardiac
evaluation performed.
""",

    "Neurology": """
Patient reports recurrent seizures and headaches.
Neurological examination performed. MRI of the brain
ordered for further evaluation.
""",

    "Gastroenterology": """
Patient presents with abdominal pain and gastrointestinal
symptoms. Endoscopic evaluation performed.
""",

    "Orthopedics": """
Patient presents with chronic knee pain following an
injury. Physical examination demonstrates decreased
range of motion. Imaging obtained for further evaluation.
"""
}


example_choice = st.selectbox(
    "Example Clinical Note",
    list(examples.keys())
)


clinical_note = st.text_area(
    "Enter Clinical Note",
    value=examples[example_choice],
    height=220,
    placeholder="Enter clinical documentation here..."
)


# ============================================================
# NOTE STATISTICS
# ============================================================

if clinical_note.strip():

    word_count = len(
        clinical_note.split()
    )

    character_count = len(
        clinical_note
    )

    estimated_tokens = int(
        word_count * 1.3
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Words",
            f"{word_count:,}"
        )

    with col2:

        st.metric(
            "Characters",
            f"{character_count:,}"
        )

    with col3:

        st.metric(
            "Estimated Tokens",
            f"{estimated_tokens:,}"
        )


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze = st.button(
    "🔍 Analyze Clinical Note",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if analyze:

    if not clinical_note.strip():

        st.warning(
            "Please enter a clinical note before analysis."
        )

    else:

        # ----------------------------------------------------
        # TF-IDF TRANSFORMATION
        # ----------------------------------------------------

        features = tfidf.transform(
            [clinical_note]
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            features
        )[0]

        classes = model.classes_


        # ----------------------------------------------------
        # RESULTS DATAFRAME
        # ----------------------------------------------------

        results = pd.DataFrame({

            "Specialty": classes,

            "Probability": probabilities

        })


        results = results.sort_values(
            "Probability",
            ascending=False
        ).reset_index(
            drop=True
        )


        # ----------------------------------------------------
        # TOP PREDICTION
        # ----------------------------------------------------

        top_prediction = results.iloc[0]

        prediction = clean_specialty(
            top_prediction["Specialty"]
        )

        confidence = float(
            top_prediction["Probability"]
        )


        # ====================================================
        # PREDICTION SUMMARY
        # ====================================================

        st.divider()

        st.markdown(
            '<div class="section-header">'
            '🎯 Prediction Result'
            '</div>',
            unsafe_allow_html=True
        )


        col1, col2 = st.columns(
            [2, 1]
        )


        with col1:

            st.markdown(
                f"""
                <div class="prediction-box">

                <div class="prediction-label">
                Predicted Medical Specialty
                </div>

                <div class="prediction-value">
                {prediction}
                </div>

                </div>
                """,
                unsafe_allow_html=True
            )


        with col2:

            st.metric(
                "Model Probability",
                f"{confidence:.2%}"
            )


        st.caption(
            """
            The probability shown is the model's estimated
            probability distribution across the available
            specialty classes. It does not represent clinical
            certainty.
            """
        )


        # ====================================================
        # TOP 3 PREDICTIONS
        # ====================================================

        st.markdown(
            '<div class="section-header">'
            '📊 Top 3 Predicted Specialties'
            '</div>',
            unsafe_allow_html=True
        )


        top3 = results.head(3).copy()

        top3["Specialty"] = top3[
            "Specialty"
        ].apply(
            clean_specialty
        )

        top3["Probability"] = (
            top3["Probability"] * 100
        ).round(2)


        display_top3 = top3.rename(
            columns={
                "Specialty":
                    "Medical Specialty",

                "Probability":
                    "Probability (%)"
            }
        )


        st.dataframe(
            display_top3,
            use_container_width=True,
            hide_index=True
        )


        # ====================================================
        # PROBABILITY DISTRIBUTION
        # ====================================================

        st.markdown(
            '<div class="section-header">'
            '📈 Prediction Probability Distribution'
            '</div>',
            unsafe_allow_html=True
        )


        chart_data = results.copy()

        chart_data["Specialty"] = (
            chart_data["Specialty"]
            .apply(clean_specialty)
        )

        chart_data = chart_data.head(10)

        chart_data = chart_data.set_index(
            "Specialty"
        )

        chart_data["Probability"] = (
            chart_data["Probability"] * 100
        )


        st.bar_chart(
            chart_data[
                "Probability"
            ]
        )


        st.caption(
            """
            The chart displays the ten highest model
            probability estimates. The remaining specialties
            received lower probabilities.
            """
        )


        # ====================================================
        # MODEL PERFORMANCE
        # ====================================================

        st.divider()

        st.markdown(
            '<div class="section-header">'
            '📋 Final Model Performance'
            '</div>',
            unsafe_allow_html=True
        )


        metric1, metric2, metric3 = st.columns(3)


        with metric1:

            st.metric(
                "Accuracy",
                "34.24%"
            )


        with metric2:

            st.metric(
                "Macro F1",
                "39.59%"
            )


        with metric3:

            st.metric(
                "Macro Recall",
                "53.91%"
            )


        st.caption(
            """
            Metrics are based on held-out test-set evaluation
            using the Medical Transcriptions Dataset.
            Macro F1 was emphasized because of substantial
            class imbalance across specialties.
            """
        )


        # ====================================================
        # MODEL SELECTION
        # ====================================================

        with st.expander(
            "🔬 Why Was This Model Selected?"
        ):

            st.write(
                """
                The final deployed model was selected based
                on held-out test-set performance, with Macro F1
                emphasized as the primary evaluation metric.

                TF-IDF + Balanced Logistic Regression achieved
                a Macro F1-score of 39.59%.

                Multinomial Naive Bayes achieved a Macro F1-score
                of 39.13%, while the ClinicalBERT embedding-based
                approach achieved a Macro F1-score of 22.40%.

                The balanced Logistic Regression model therefore
                provided the strongest overall class-level
                performance among the evaluated approaches.
                """
            )


        # ====================================================
        # NLP PIPELINE
        # ====================================================

        with st.expander(
            "🧠 Clinical NLP Pipeline"
        ):

            st.code(
                """
Clinical Note
      ↓
Text Cleaning
      ↓
Tokenization
      ↓
Stop-Word Removal
      ↓
Lemmatization
      ↓
TF-IDF Vectorization
      ↓
Balanced Logistic Regression
      ↓
Medical Specialty Prediction
                """,
                language="text"
            )


        # ====================================================
        # HEALTHCARE APPLICATIONS
        # ====================================================

        with st.expander(
            "🏥 Potential Healthcare Applications"
        ):

            st.write(
                """
                Potential applications of automated clinical
                document classification include:

                • Clinical document routing

                • Medical information organization

                • Clinical document retrieval

                • Medical coding workflow support

                • Healthcare information management

                • Clinical NLP research
                """
            )


        # ====================================================
        # LIMITATIONS
        # ====================================================

        with st.expander(
            "⚠️ Model Limitations"
        ):

            st.write(
                """
                This model has several important limitations:

                • The dataset contains substantial class
                  imbalance across medical specialties.

                • Some specialties contain relatively few
                  clinical notes.

                • TF-IDF does not fully capture word order,
                  contextual meaning, or clinical negation.

                • The model was developed using the Medical
                  Transcriptions Dataset and may not generalize
                  to other clinical populations or documentation
                  systems.

                • The model has not undergone external clinical
                  validation.

                • Predictions should not be used for diagnosis
                  or autonomous clinical decision-making.
                """
            )


        # ====================================================
        # FUTURE DEVELOPMENT
        # ====================================================

        with st.expander(
            "🚀 Future Development"
        ):

            st.write(
                """
                Future development could include:

                • Fine-tuning ClinicalBERT for the classification
                  task

                • Evaluating additional biomedical transformers

                • Clinical Named Entity Recognition

                • Clinical negation detection

                • Medical concept normalization

                • FHIR/EHR integration

                • REST API deployment

                • Model monitoring and drift detection

                • Evaluation on larger and more diverse
                  clinical datasets
                """
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    """
Clinical NLP Specialty Classifier • Educational Research Prototype
"""
)

st.caption(
    """
Model: TF-IDF + Balanced Logistic Regression |
Dataset: Medical Transcriptions Dataset |
Primary Metric: Macro F1
"""
)
