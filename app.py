
import streamlit as st
import pandas as pd
import joblib
import os

from preprocessing import preprocess_clinical_text


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Research Application",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# 2. CONSTANTS
# ============================================================

PROJECT_TITLE = (
    "Clinical NLP Pipeline for Automated "
    "Medical Specialty Classification"
)

RESEARCH_QUESTION = """
Can Natural Language Processing and Machine Learning classify
clinical transcription documents into their corresponding medical
specialties using only the textual content of the documents, and
how does traditional TF-IDF-based text representation compare
with pretrained Bio_ClinicalBERT contextual embeddings in
classification performance?
"""

METRICS_FILE = "model_comparison.csv"
SPECIALTY_FILE = "specialty_performance.csv"


# ============================================================
# 3. LOAD MODEL ARTIFACTS
# ============================================================

@st.cache_resource
def load_model_artifacts():

    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    model = joblib.load("tfidf_logistic_regression.pkl")

    return vectorizer, model


try:
    vectorizer, model = load_model_artifacts()

except Exception as error:

    st.error(
        "Unable to load the trained model artifacts. "
        "Make sure the model files are in the application directory."
    )

    st.exception(error)
    st.stop()


# ============================================================
# 4. LOAD RESEARCH RESULTS
# ============================================================

@st.cache_data
def load_comparison_results():

    if os.path.exists(METRICS_FILE):

        return pd.read_csv(METRICS_FILE)

    return None


@st.cache_data
def load_specialty_results():

    if os.path.exists(SPECIALTY_FILE):

        return pd.read_csv(SPECIALTY_FILE)

    return None


comparison_results = load_comparison_results()

specialty_results = load_specialty_results()


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================

def predict_specialty(clinical_note):

    cleaned_text = preprocess_clinical_text(clinical_note)

    text_features = vectorizer.transform([cleaned_text])

    probabilities = model.predict_proba(text_features)[0]

    top_indices = probabilities.argsort()[-3:][::-1]

    top_predictions = [

        {
            "specialty": model.classes_[index],

            "probability": float(probabilities[index])

        }

        for index in top_indices

    ]

    return top_predictions


# ============================================================
# 6. APPLICATION HEADER
# ============================================================

st.title("🩺 Clinical NLP Research Application")

st.write(
    """
    An interactive research application investigating the use of
    Natural Language Processing and Machine Learning to classify
    clinical transcription documents into medical specialties.
    """
)

st.caption(
    "Research prototype | Clinical NLP | Machine Learning"
)

st.divider()


# ============================================================
# 7. RESEARCH NAVIGATION
# ============================================================

page = st.sidebar.radio(

    "Research Navigation",

    [

        "Research Overview",

        "Clinical Note Classification",

        "Model Performance Comparison",

        "Research Findings"

    ]

)


# ============================================================
# PAGE 1: RESEARCH OVERVIEW
# ============================================================

if page == "Research Overview":

    st.header("Research Overview")

    st.subheader(PROJECT_TITLE)

    st.write(
        """
        Healthcare organizations generate substantial amounts
        of unstructured clinical documentation.

        These documents contain valuable clinical information,
        but their free-text format makes automated organization
        and analysis challenging.

        This research investigates how Natural Language Processing
        and machine learning can classify clinical transcription
        documents into their corresponding medical specialties.
        """
    )

    st.divider()

    st.subheader("Primary Research Question")

    st.info(RESEARCH_QUESTION)

    st.subheader("Research Objectives")

    objectives = [

        "Develop a Clinical NLP pipeline for medical specialty classification.",

        "Transform clinical text into numerical features using TF-IDF.",

        "Evaluate class-balanced traditional machine learning classifiers.",

        "Generate contextual clinical text embeddings using pretrained ClinicalBERT.",

        "Compare traditional TF-IDF representations with ClinicalBERT embeddings.",

        "Identify the strongest-performing model using Macro F1-score."

    ]

    for objective in objectives:

        st.markdown(f"- {objective}")

    st.divider()

    st.subheader("Research Dataset")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Clinical Documents",
            "4,964"
        )

    with col2:

        st.metric(
            "Medical Specialties",
            "40"
        )

    st.caption(
        "Dataset: MTSamples clinical transcription dataset. "
        "Document count reflects the cleaned dataset described "
        "in the research notebook."
    )

    st.divider()

    st.subheader("Research Methodology")

    st.markdown(
        """
        **Traditional NLP Approach**

        1. Clinical text preprocessing
        2. TF-IDF feature extraction
        3. Class-balanced Logistic Regression
        4. Multinomial Naive Bayes
        5. Hyperparameter tuning

        **Transformer-Based NLP Approach**

        1. Clinical text preprocessing
        2. Pretrained Bio_ClinicalBERT contextual embeddings
        3. Extraction of the 768-dimensional CLS representation
        4. Class-balanced Logistic Regression

        ClinicalBERT was used as a frozen feature extractor,
        not fine-tuned end-to-end.
        """
    )

    st.divider()

    st.subheader("Model Evaluation Strategy")

    st.write(
        """
        Both approaches are evaluated using the same held-out
        test dataset and classification metrics.

        Macro F1-score is emphasized as the primary model-selection
        metric because the dataset contains imbalanced specialty
        classes.
        """
    )

    st.markdown(
        """
        - Accuracy
        - Macro Precision
        - Macro Recall
        - Macro F1
        - Weighted F1
        """
    )


# ============================================================
# PAGE 2: CLINICAL NOTE CLASSIFICATION
# ============================================================

elif page == "Clinical Note Classification":

    st.header("Clinical Note Classification")

    st.write(
        """
        This section demonstrates the selected
        TF-IDF + Class-Balanced Logistic Regression model.

        Enter a clinical transcription to generate a predicted
        medical specialty.
        """
    )

    st.caption(
        "Model: TF-IDF + Class-Balanced Logistic Regression"
    )

    clinical_note = st.text_area(

        "Enter a clinical transcription:",

        height=250,

        placeholder=(
            "Example: Patient presents with chest pain and "
            "shortness of breath. ECG shows ST-segment elevation. "
            "Cardiology consultation requested."
        )

    )

    if st.button(
        "Classify Clinical Note",
        type="primary"
    ):

        if not clinical_note.strip():

            st.warning(
                "Please enter a clinical note."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing clinical documentation..."
                ):

                    predictions = predict_specialty(
                        clinical_note
                    )

                st.divider()

                st.subheader("Classification Results")

                best_prediction = predictions[0]

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Medical Specialty",
                        best_prediction["specialty"]
                    )

                with col2:

                    st.metric(
                        "Top Model Probability",
                        f"{best_prediction['probability']:.2%}"
                    )

                st.divider()

                st.subheader("Top Three Predicted Specialties")

                for rank, prediction in enumerate(
                    predictions,
                    start=1
                ):

                    st.write(
                        f"**{rank}. {prediction['specialty']}**"
                    )

                    st.progress(
                        prediction["probability"]
                    )

                    st.caption(
                        f"Model probability: "
                        f"{prediction['probability']:.2%}"
                    )

                st.info(
                    """
                    These values are model-generated class probabilities.
                    They should not be interpreted as clinically validated
                    confidence scores.
                    """
                )

            except Exception as error:

                st.error(
                    "An error occurred during classification."
                )

                st.exception(error)


# ============================================================
# PAGE 3: MODEL PERFORMANCE COMPARISON
# ============================================================

elif page == "Model Performance Comparison":

    st.header("Traditional NLP vs. Transformer-Based NLP")

    st.write(
        """
        This section addresses the second part of the research
        question by comparing traditional TF-IDF features with
        pretrained ClinicalBERT contextual embeddings.
        """
    )

    st.subheader("Models Evaluated")

    st.markdown(
        """
        **Traditional NLP**

        - TF-IDF + Class-Balanced Logistic Regression
        - TF-IDF + Class-Balanced Multinomial Naive Bayes
        - TF-IDF + Tuned Class-Balanced Logistic Regression

        **Transformer-Based NLP**

        - Bio_ClinicalBERT Embeddings + Class-Balanced
          Logistic Regression
        """
    )

    st.divider()

    st.subheader("Evaluation Metrics")

    st.write(
        """
        Macro F1 is the primary comparison metric.
        Macro averaging gives each specialty equal weight,
        helping account for class imbalance.
        """
    )

    if comparison_results is not None:

        required_columns = [

            "Model",

            "Accuracy (%)",

            "Macro Precision (%)",

            "Macro Recall (%)",

            "Macro F1 (%)",

            "Weighted F1 (%)"

        ]

        missing_columns = [

            col for col in required_columns

            if col not in comparison_results.columns

        ]

        if missing_columns:

            st.error(
                "The model comparison CSV is missing these columns: "
                + ", ".join(missing_columns)
            )

        else:

            st.dataframe(
                comparison_results,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Macro F1 Performance Comparison")

            chart_data = comparison_results.set_index(
                "Model"
            )[["Macro F1 (%)"]]

            st.bar_chart(chart_data)

            best_model = comparison_results.loc[
                comparison_results["Macro F1 (%)"].idxmax()
            ]

            st.success(
                f"Highest Macro F1 in the uploaded evaluation: "
                f"{best_model['Model']} "
                f"({best_model['Macro F1 (%)']:.2f}%)"
            )

            st.caption(
                "Model comparison is based on the supplied "
                "held-out test-set evaluation results."
            )

    else:

        st.warning(
            f"Place your verified {METRICS_FILE} file in the "
            "same directory as app.py to display the model comparison."
        )

        st.code(
            """
Model,Accuracy (%),Macro Precision (%),Macro Recall (%),Macro F1 (%),Weighted F1 (%)
TF-IDF + Balanced Logistic Regression,0,0,0,0,0
Bio_ClinicalBERT Embeddings + Balanced Logistic Regression,0,0,0,0,0
            """,
            language="csv"
        )

        st.caption(
            "Example format only. Replace the zero values with "
            "your verified notebook results."
        )


# ============================================================
# PAGE 4: RESEARCH FINDINGS
# ============================================================

elif page == "Research Findings":

    st.header("Research Findings and Interpretation")

    st.write(
        """
        This section interprets the experimental results and
        discusses the implications of the comparison between
        traditional NLP and transformer-based NLP.
        """
    )

    if comparison_results is not None:

        required_columns = [
            "Model",
            "Macro F1 (%)",
            "Macro Recall (%)"
        ]

        if all(
            col in comparison_results.columns
            for col in required_columns
        ):

            best_model = comparison_results.loc[
                comparison_results["Macro F1 (%)"].idxmax()
            ]

            st.subheader("Best Performing Model")

            st.metric(
                "Highest Macro F1",
                f"{best_model['Macro F1 (%)']:.2f}%"
            )

            st.write(
                f"Based on the uploaded evaluation results, "
                f"**{best_model['Model']}** achieved the highest "
                f"Macro F1-score."
            )

            bert_rows = comparison_results[
                comparison_results["Model"].str.contains(
                    "ClinicalBERT",
                    case=False,
                    na=False
                )
            ]

            tfidf_rows = comparison_results[
                comparison_results["Model"].str.contains(
                    "TF-IDF",
                    case=False,
                    na=False
                )
            ]

            if not bert_rows.empty and not tfidf_rows.empty:

                best_tfidf = tfidf_rows.loc[
                    tfidf_rows["Macro F1 (%)"].idxmax()
                ]

                bert_model = bert_rows.iloc[0]

                difference = (
                    best_tfidf["Macro F1 (%)"]
                    - bert_model["Macro F1 (%)"]
                )

                st.divider()

                st.subheader("TF-IDF vs. ClinicalBERT")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Best TF-IDF Macro F1",
                    f"{best_tfidf['Macro F1 (%)']:.2f}%"
                )

                col2.metric(
                    "ClinicalBERT Macro F1",
                    f"{bert_model['Macro F1 (%)']:.2f}%"
                )

                col3.metric(
                    "Difference",
                    f"{abs(difference):.2f} percentage points",
                    delta=(
                        f"{'TF-IDF higher' if difference >= 0 else 'ClinicalBERT higher'}"
                    )
                )

                if difference > 0:

                    st.write(
                        """
                        The strongest TF-IDF configuration achieved
                        a higher Macro F1-score than the ClinicalBERT
                        embedding configuration in this evaluation.
                        """
                    )

                elif difference < 0:

                    st.write(
                        """
                        The ClinicalBERT embedding configuration
                        achieved a higher Macro F1-score than the
                        strongest TF-IDF configuration.
                        """
                    )

                else:

                    st.write(
                        "Both approaches achieved the same Macro F1-score."
                    )

        else:

            st.warning(
                "The comparison file does not contain all the "
                "columns needed for research interpretation."
            )

    else:

        st.info(
            "Verified model comparison results are required "
            "before displaying quantitative research findings."
        )

    st.divider()

    st.subheader("Specialty-Level Performance")

    if specialty_results is not None:

        required_specialty_columns = [
            "Specialty",
            "precision",
            "recall",
            "f1-score",
            "support"
        ]

        if all(
            col in specialty_results.columns
            for col in required_specialty_columns
        ):

            st.dataframe(
                specialty_results.sort_values(
                    "f1-score",
                    ascending=True
                ),
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                specialty_results.set_index("Specialty")[
                    ["f1-score"]
                ]
            )

        else:

            st.warning(
                "The specialty performance file has an unexpected format."
            )

    else:

        st.info(
            f"Add {SPECIALTY_FILE} to display class-level performance."
        )

    st.divider()

    st.subheader("Research Limitations")

    st.markdown(
        """
        - The dataset contains substantial class imbalance.
        - Some specialties have relatively few clinical documents.
        - ClinicalBERT was used as a frozen feature extractor,
          not fine-tuned for this classification task.
        - The ClinicalBERT implementation used a maximum sequence
          length of 256 tokens.
        - The [CLS] embedding was used as the document-level
          contextual representation.
        - Performance on this dataset does not establish
          generalizability to other clinical populations or
          healthcare organizations.
        """
    )

    st.subheader("Future Research Directions")

    st.markdown(
        """
        - Task-specific ClinicalBERT fine-tuning.
        - Alternative contextual embedding and pooling strategies.
        - Improved representation of underrepresented specialties.
        - Evaluation on larger and more diverse clinical datasets.
        - External validation using independent clinical documents.
        """
    )


# ============================================================
# 8. APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    """
    Clinical NLP Research Application |
    Python | Scikit-learn | TF-IDF | Bio_ClinicalBERT | Streamlit

    Research prototype only. Not intended for clinical diagnosis,
    treatment recommendations, or autonomous clinical decision-making.
    """
)
