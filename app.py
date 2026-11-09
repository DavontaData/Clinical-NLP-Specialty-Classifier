
import streamlit as st
import joblib

from preprocessing import preprocess_clinical_text


# --------------------------------------------------
# 1. Streamlit Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Clinical NLP Specialty Classifier",
    page_icon="🩺",
    layout="wide"
)


# --------------------------------------------------
# 2. Application Header
# --------------------------------------------------

st.title("Clinical NLP Specialty Classifier")

st.write(
    "An NLP application for classifying "
    "clinical text into medical specialties."
)


# --------------------------------------------------
# 3. Load Trained Model Artifacts
# --------------------------------------------------

vectorizer = joblib.load("tfidf_vectorizer.pkl")

model = joblib.load("tfidf_logistic_regression.pkl")


# --------------------------------------------------
# 4. Prediction Function
# --------------------------------------------------

def predict_specialty(clinical_note):

    # Step 1: Preprocess the clinical note
    cleaned_text = preprocess_clinical_text(clinical_note)

    # Step 2: Convert text into TF-IDF features
    text_features = vectorizer.transform([cleaned_text])

    # Step 3: Generate prediction
    prediction = model.predict(text_features)

    # Step 4: Get prediction probabilities
    probabilities = model.predict_proba(text_features)

    # Step 5: Identify highest probability
    confidence = probabilities.max()

    return prediction[0], confidence


# --------------------------------------------------
# 5. Clinical Note Input
# --------------------------------------------------

st.header("Clinical Note Classification")

clinical_note = st.text_area(
    "Enter a clinical note:",
    height=250,
    placeholder="Enter clinical text here..."
)

# --------------------------------------------------
# 6. Prediction Button and Results
# --------------------------------------------------

if st.button("Classify Clinical Note"):

    if clinical_note.strip() == "":
        st.warning("Please enter a clinical note first.")

    else:
        with st.spinner("Analyzing clinical note..."):

            predicted_specialty, confidence = predict_specialty(
                clinical_note
            )

        st.subheader("Prediction Results")

        st.success(f"Predicted Specialty: {predicted_specialty}")

        st.write(
            f"Model Probability: {confidence:.2%}"
        )
