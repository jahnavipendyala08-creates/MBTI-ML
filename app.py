import streamlit as st
import joblib

# Load trained ML components
tf = joblib.load("tf-idf vectorizer.pkl")
model = joblib.load("model.pkl")

# Page configuration
st.set_page_config(
    page_title="MBTI Personality Predictor",
    layout="wide"
)

# Title
st.title("MBTI Personality Predictor")

st.write(
    "Discover your personality type through my "
    "Machine Learning model."
)

# Two columns
left, right = st.columns(2)

with left:
    st.subheader("Tell us about yourself")

    user_text = st.text_area(
        "Write a few sentences about yourself:",
        height=250,
        max_chars=10000
    )

    predict = st.button("Predict my personality")

with right:
    st.subheader("Your prediction")

    if predict:
        if user_text.strip():

            # Convert text into numerical features
            text_vector = tf.transform([user_text])

            # Predict personality
            prediction = model.predict(text_vector)[0]

            # Get prediction probabilities
            probabilities = model.predict_proba(text_vector)[0]

            st.success(f"Your MBTI type is: {prediction}")

            st.write("Prediction possibilities")

            top_predictions = sorted(
                    zip(model.classes_, probabilities),
                    key=lambda x: x[1],
                    reverse=True
                )[:5]

            for personality, probability in top_predictions:

                st.write(f"**{personality} — {probability:.2%}**")

                st.progress(float(probability))

        else:
            st.warning("Please enter some text first.")

# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #FFF7ED;
}

[data-testid="stHeader"] {
    background-color: #FFF7ED;
}

</style>
""", unsafe_allow_html=True)