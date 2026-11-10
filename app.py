
import streamlit as st
import joblib

from preprocessing import preprocess_clinical_text


# ==================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Clinical NLP Specialty Classifier",
    page_icon="🩺",
    layout="wide"
)


# ==================================================
# 2. APPLICATION HEADER
# ==================================================

st.title("🩺 Clinical NLP Specialty Classifier")

st.write(
    """
    An end-to-end Clinical Natural Language Processing application
    that uses machine learning to classify clinical text into
    corresponding medical specialties.
    """
)

st.divider()


# ==================================================
# 3. LOAD TRAINED MODEL ARTIFACTS
# ==================================================

@st.cache_resource
def load_model_artifacts():

    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    model = joblib.load("tfidf_logistic_regression.pkl")

    return vectorizer, model


vectorizer, model = load_model_artifacts()


# ==================================================
# 4. PREDICTION FUNCTION
# ==================================================

def predict_specialty(clinical_note):

    # Step 1: Preprocess clinical text
    cleaned_text = preprocess_clinical_text(clinical_note)

    # Step 2: Transform text into TF-IDF features
    text_features = vectorizer.transform([cleaned_text])

    # Step 3: Generate prediction probabilities
    probabilities = model.predict_proba(text_features)[0]

    # Step 4: Identify the three highest-scoring classes
    top_indices = probabilities.argsort()[-3:][::-1]

    # Step 5: Organize predictions
    top_predictions = [
        {
            "specialty": model.classes_[index],
            "probability": float(probabilities[index])
        }
        for index in top_indices
    ]

    return top_predictions


# ==================================================
# 5. CLINICAL NOTE INPUT
# ==================================================

st.header("Clinical Note Classification")

st.write(
    "Enter clinical text below to generate a predicted medical specialty."
)

clinical_note = st.text_area(
    "Enter a clinical note:",
    height=250,
    placeholder=(
        "Example: Patient presents with chest pain and shortness "
        "of breath. ECG shows ST-segment elevation. "
        "Cardiology consultation requested."
    )
)


# ==================================================
# 6. PREDICTION AND RESULTS
# ==================================================

if st.button("Classify Clinical Note", type="primary"):

    if not clinical_note.strip():

        st.warning("Please enter a clinical note first.")

    else:

        try:

            with st.spinner("Analyzing clinical note..."):

                top_predictions = predict_specialty(clinical_note)

            st.divider()

            # ------------------------------------------
            # Highest-ranked prediction
            # ------------------------------------------

            st.subheader("Prediction Results")

            best_prediction = top_predictions[0]

            st.success(
                f"Predicted Specialty: {best_prediction['specialty']}"
            )

            st.metric(
                label="Top Model Probability",
                value=f"{best_prediction['probability']:.2%}"
            )

            # ------------------------------------------
            # Top three predictions
            # ------------------------------------------

            st.subheader("Top Three Specialty Predictions")

            st.caption(
                "Specialties ranked by the model's predicted class probabilities."
            )

            for rank, prediction in enumerate(top_predictions, start=1):

                st.write(
                    f"**{rank}. {prediction['specialty']}**"
                )

                st.progress(prediction["probability"])

                st.caption(
                    f"Model probability: {prediction['probability']:.2%}"
                )

        except Exception as error:

            st.error(
                "An error occurred while processing the clinical note."
            )

            st.exception(error)


# ==================================================
# 7. APPLICATION INFORMATION
# ==================================================

st.divider()

st.subheader("About This Application")

st.write(
    """
    This application uses a trained TF-IDF and Balanced Logistic
    Regression model developed through a Clinical NLP research project.

    The model was selected after comparing traditional machine learning
    approaches with pretrained ClinicalBERT contextual embeddings.

    The application demonstrates research-based clinical text
    classification and is not intended for clinical diagnosis,
    treatment recommendations, or autonomous clinical decision-making.
    """
)

st.caption(
    "Research prototype | Clinical NLP | Python | Scikit-learn | Streamlit"
)
