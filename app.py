import os

import joblib
import pandas as pd
import streamlit as st

from preprocessing import preprocess_clinical_text


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Clinical NLP Research Application",
    page_icon="🩺",
    layout="wide",
)


# ============================================================
# 2. PROJECT INFORMATION AND VERIFIED MODEL RESULTS
# ============================================================

PROJECT_TITLE = (
    "Clinical NLP Pipeline for Automated "
    "Medical Specialty Classification"
)

RESEARCH_QUESTION = (
    "Can Natural Language Processing and Machine Learning classify "
    "clinical transcription documents into their corresponding medical "
    "specialties using only the textual content of the documents, and "
    "how does traditional TF-IDF-based text representation compare with "
    "pretrained Bio_ClinicalBERT contextual embeddings in "
    "classification performance?"
)

# Verified results from your model comparison tables.
# All values are percentages.

MODEL_RESULTS = pd.DataFrame(
    [
        {
            "Model": "TF-IDF + Balanced Multinomial Naive Bayes",
            "Accuracy (%)": 33.33,
            "Macro Precision (%)": 33.97,
            "Macro Recall (%)": 60.82,
            "Macro F1 (%)": 38.39,
            "Weighted F1 (%)": 29.24,
        },
        {
            "Model": "TF-IDF + Balanced Logistic Regression",
            "Accuracy (%)": 34.04,
            "Macro Precision (%)": 34.36,
            "Macro Recall (%)": 52.32,
            "Macro F1 (%)": 39.11,
            "Weighted F1 (%)": 30.05,
        },
        {
            "Model": "TF-IDF + Tuned Balanced Logistic Regression",
            "Accuracy (%)": 34.04,
            "Macro Precision (%)": 34.36,
            "Macro Recall (%)": 52.32,
            "Macro F1 (%)": 39.11,
            "Weighted F1 (%)": 30.05,
        },
        {
            "Model": (
                "ClinicalBERT Embeddings + Balanced Logistic Regression"
            ),
            "Accuracy (%)": 26.89,
            "Macro Precision (%)": 21.51,
            "Macro Recall (%)": 30.11,
            "Macro F1 (%)": 24.06,
            "Weighted F1 (%)": 23.77,
        },
    ]
)

SPECIALTY_FILE = "specialty_performance.csv"


# ============================================================
# 3. LOAD THE SELECTED LIVE CLASSIFICATION MODEL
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
        "The live classification model could not be loaded. "
        "Confirm that tfidf_vectorizer.pkl and "
        "tfidf_logistic_regression.pkl are in the same folder as app.py."
    )

    st.exception(error)

    st.stop()


# ============================================================
# 4. OPTIONAL SPECIALTY-LEVEL RESULTS
# ============================================================

@st.cache_data
def load_specialty_results():

    if os.path.exists(SPECIALTY_FILE):

        return pd.read_csv(SPECIALTY_FILE)

    return None


specialty_results = load_specialty_results()


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================

def predict_specialty(clinical_note: str, top_n: int = 3):

    # Step 1: Preprocess clinical text
    cleaned_text = preprocess_clinical_text(clinical_note)

    if not cleaned_text or not cleaned_text.strip():

        raise ValueError(
            "The note contains no usable text after preprocessing."
        )

    # Step 2: Convert text into TF-IDF features
    text_features = vectorizer.transform([cleaned_text])

    # Step 3: Generate prediction probabilities
    probabilities = model.predict_proba(text_features)[0]

    # Step 4: Identify the highest-scoring classes
    number_to_return = min(top_n, len(model.classes_))

    top_indices = probabilities.argsort()[-number_to_return:][::-1]

    # Step 5: Organize predictions
    top_predictions = [

        {
            "specialty": str(model.classes_[index]),

            "probability": float(probabilities[index]),
        }

        for index in top_indices

    ]

    return top_predictions


# ============================================================
# 6. APPLICATION HEADER AND NAVIGATION
# ============================================================

st.title("🩺 Clinical NLP Research Application")

st.write(
    """
    An interactive research prototype exploring automated medical
    specialty classification from clinical transcription text.
    """
)

st.caption(
    "Research prototype | Clinical NLP | Machine Learning | Streamlit"
)

# Sidebar navigation

page = st.sidebar.radio(

    "Research Navigation",

    [
        "Research Overview",
        "Clinical Note Classification",
        "Model Performance Comparison",
        "Research Findings",
    ]

)

st.sidebar.divider()

st.sidebar.caption(
    "The live classifier uses the selected TF-IDF + "
    "Balanced Logistic Regression model."
)


# ============================================================
# PAGE 1: RESEARCH OVERVIEW
# ============================================================

if page == "Research Overview":

    st.header("Research Overview")

    st.subheader(PROJECT_TITLE)

    st.write(
        """
        Healthcare organizations generate large amounts of unstructured
        clinical documentation. These documents contain useful clinical
        information, but their free-text format can make automated
        organization and analysis challenging.

        This project investigates whether Natural Language Processing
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

        "Generate contextual clinical text embeddings using pretrained Bio_ClinicalBERT.",

        "Compare traditional TF-IDF representations with ClinicalBERT embeddings.",

        "Use Macro F1-score as the primary model-selection metric.",

    ]

    for objective in objectives:

        st.markdown(f"- {objective}")

    st.divider()

    st.subheader("Research Dataset")

    col1, col2 = st.columns(2)

    col1.metric(
        "Cleaned clinical documents",
        "4,964"
    )

    col2.metric(
        "Medical specialties",
        "40"
    )

    st.caption(
        "Dataset: MTSamples clinical transcription dataset. "
        "Counts are based on the project information supplied."
    )

    st.divider()

    st.subheader("Research Methodology")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Traditional NLP Approach**")

        st.markdown(
            """
            1. Clinical text preprocessing
            2. TF-IDF feature extraction
            3. Class-balanced Logistic Regression
            4. Class-balanced Multinomial Naive Bayes
            5. Logistic Regression hyperparameter tuning
            """
        )

    with col2:

        st.markdown("**Transformer-Based NLP Approach**")

        st.markdown(
            """
            1. Clinical text preprocessing
            2. Pretrained Bio_ClinicalBERT
            3. Frozen contextual embedding extraction
            4. Class-balanced Logistic Regression
            """
        )

    st.warning(
        "Bio_ClinicalBERT was used as a frozen feature extractor "
        "in this experiment; it was not fine-tuned end-to-end."
    )

    st.divider()

    st.subheader("Model Evaluation")

    st.write(
        """
        Macro F1 is emphasized because it gives each specialty equal
        weight, which is useful when class frequencies are imbalanced.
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
        Enter a clinical transcription to generate the model's
        highest-ranked medical specialty predictions.
        """
    )

    st.caption(
        "Live model: TF-IDF + Balanced Logistic Regression"
    )

    clinical_note = st.text_area(

        "Enter a clinical transcription:",

        height=250,

        placeholder=(
            "Example: Patient presents with chest pain and shortness "
            "of breath. ECG shows ST-segment elevation. "
            "Cardiology consultation requested."
        ),

    )

    if st.button("Classify Clinical Note", type="primary"):

        if not clinical_note.strip():

            st.warning("Please enter a clinical note first.")

        else:

            try:

                with st.spinner("Analyzing clinical documentation..."):

                    predictions = predict_specialty(clinical_note)

                st.divider()

                st.subheader("Classification Results")

                best_prediction = predictions[0]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Top Predicted Specialty",
                    best_prediction["specialty"]
                )

                col2.metric(
                    "Top Model Probability",
                    f"{best_prediction['probability']:.2%}"
                )

                st.subheader("Top Specialty Predictions")

                for rank, prediction in enumerate(
                    predictions,
                    start=1
                ):

                    st.markdown(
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
                    These are model-generated class probabilities,
                    not clinically validated confidence scores.
                    """
                )

            except Exception as error:

                st.error(
                    "The clinical note could not be classified. "
                    "Check the preprocessing function and saved model files."
                )

                st.exception(error)


# ============================================================
# PAGE 3: MODEL PERFORMANCE COMPARISON
# ============================================================

elif page == "Model Performance Comparison":

    st.header("Traditional NLP vs. Transformer-Based NLP")

    st.write(
        """
        This comparison addresses how TF-IDF text representations
        performed relative to frozen Bio_ClinicalBERT contextual
        embeddings in the reported experiment.
        """
    )

    st.subheader("Models Evaluated")

    st.markdown(
        """
        **Traditional NLP**

        - TF-IDF + Balanced Multinomial Naive Bayes
        - TF-IDF + Balanced Logistic Regression
        - TF-IDF + Tuned Balanced Logistic Regression

        **Transformer-Based NLP**

        - ClinicalBERT Embeddings + Balanced Logistic Regression
        """
    )

    st.divider()

    st.subheader("Reported Evaluation Results")

    st.dataframe(
        MODEL_RESULTS,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Values are percentages transcribed from the model-comparison "
        "tables supplied for this project."
    )

    st.divider()

    st.subheader("Macro F1 Comparison")

    macro_f1_chart = (

        MODEL_RESULTS[["Model", "Macro F1 (%)"]]

        .set_index("Model")

        .sort_values("Macro F1 (%)", ascending=False)

    )

    st.bar_chart(macro_f1_chart)

    best_model = MODEL_RESULTS.loc[
        MODEL_RESULTS["Macro F1 (%)"].idxmax()
    ]

    st.success(
        f"Highest reported Macro F1: {best_model['Model']} "
        f"({best_model['Macro F1 (%)']:.2f}%)."
    )

    st.divider()

    st.subheader("Compare the Two Primary Approaches")

    tfidf_row = MODEL_RESULTS[

        MODEL_RESULTS["Model"]
        == "TF-IDF + Balanced Logistic Regression"

    ].iloc[0]

    bert_row = MODEL_RESULTS[

        MODEL_RESULTS["Model"]
        == "ClinicalBERT Embeddings + Balanced Logistic Regression"

    ].iloc[0]

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "TF-IDF Macro F1",
        f"{tfidf_row['Macro F1 (%)']:.2f}%"
    )

    metric_cols[1].metric(
        "ClinicalBERT Macro F1",
        f"{bert_row['Macro F1 (%)']:.2f}%"
    )

    metric_cols[2].metric(
        "Difference",
        f"{tfidf_row['Macro F1 (%)'] - bert_row['Macro F1 (%)']:.2f} pp"
    )

    st.write(
        """
        In the supplied results, TF-IDF + Balanced Logistic Regression
        achieved a higher Macro F1 than the frozen ClinicalBERT
        embedding approach.
        """
    )


# ============================================================
# PAGE 4: RESEARCH FINDINGS
# ============================================================

elif page == "Research Findings":

    st.header("Research Findings and Interpretation")

    st.subheader("Main Finding")

    tfidf_row = MODEL_RESULTS[

        MODEL_RESULTS["Model"]
        == "TF-IDF + Balanced Logistic Regression"

    ].iloc[0]

    bert_row = MODEL_RESULTS[

        MODEL_RESULTS["Model"]
        == "ClinicalBERT Embeddings + Balanced Logistic Regression"

    ].iloc[0]

    macro_f1_difference = (

        tfidf_row["Macro F1 (%)"]
        - bert_row["Macro F1 (%)"]

    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "TF-IDF Macro F1",
        f"{tfidf_row['Macro F1 (%)']:.2f}%"
    )

    col2.metric(
        "ClinicalBERT Macro F1",
        f"{bert_row['Macro F1 (%)']:.2f}%"
    )

    col3.metric(
        "Difference",
        f"{macro_f1_difference:.2f} percentage points"
    )

    st.write(
        """
        The TF-IDF + Balanced Logistic Regression model achieved
        higher reported performance than the frozen ClinicalBERT
        embedding + Balanced Logistic Regression model across all
        five metrics in the supplied comparison.
        """
    )

    st.subheader("Interpretation")

    st.markdown(
        """
        - The TF-IDF + Balanced Logistic Regression model achieved the
          highest Macro F1 among the two primary approaches.

        - The balanced Multinomial Naive Bayes model achieved the
          highest Macro Recall among the three TF-IDF configurations.

        - The tuned Logistic Regression results shown were identical
          to the untuned Logistic Regression results.

        - The results do not establish that TF-IDF is universally
          superior to transformer-based models.
        """
    )

    st.warning(
        """
        The ClinicalBERT experiment used frozen embeddings followed
        by Logistic Regression. These findings should not be generalized
        to end-to-end fine-tuned ClinicalBERT models.
        """
    )

    st.divider()

    st.subheader("Specialty-Level Performance")

    if specialty_results is not None:

        required_columns = [

            "Specialty",
            "precision",
            "recall",
            "f1-score",
            "support",

        ]

        missing_columns = [

            column

            for column in required_columns

            if column not in specialty_results.columns

        ]

        if missing_columns:

            st.error(
                "The specialty performance CSV is missing: "
                + ", ".join(missing_columns)
            )

        else:

            specialty_display = specialty_results.sort_values(
                "f1-score",
                ascending=False
            )

            st.dataframe(
                specialty_display,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Specialty-Level F1 Scores")

            st.bar_chart(
                specialty_results.set_index("Specialty")[["f1-score"]]
            )

    else:

        st.info(
            f"Optional: add {SPECIALTY_FILE} to the application folder "
            "to display precision, recall, F1-score, and support "
            "for individual specialties."
        )

    st.divider()

    st.subheader("Research Limitations")

    st.markdown(
        """
        - The dataset contains imbalanced specialty classes.
        - Some specialties may have relatively few clinical documents.
        - ClinicalBERT was used as a frozen feature extractor, not
          fine-tuned end-to-end.
        - The ClinicalBERT implementation used a maximum sequence
          length of 256 tokens and the CLS embedding as the
          document-level representation.
        - Performance on this dataset does not establish
          generalizability to other clinical datasets or healthcare
          organizations.
        """
    )

    st.subheader("Future Research Directions")

    st.markdown(
        """
        - Fine-tune ClinicalBERT for the specialty classification task.
        - Evaluate alternative contextual embedding and pooling strategies.
        - Improve representation of underrepresented specialties.
        - Evaluate on larger and more diverse clinical datasets.
        - Perform external validation using independent clinical documents.
        """
    )


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.caption(
    "Clinical NLP Research Application | Python | Scikit-learn | "
    "TF-IDF | Bio_ClinicalBERT | Streamlit"
)

st.caption(
    "Research prototype only. Not intended for clinical diagnosis, "
    "treatment recommendations, or autonomous clinical decision-making."
)
