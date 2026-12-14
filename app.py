import streamlit as st
import pandas as pd
import joblib

st.title("Titanic Survival Prediction")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.selectbox("Gender", ["Female", "Male"])
age = st.slider("Age", 1, 80, 25)
fare = st.slider("Ticket Fare", 0.0, 500.0, 30.0)

if st.button("Predict Survival"):
    try:
        model = load_model()

        gender = 1 if sex == "Female" else 0

        data = pd.DataFrame(
            [[pclass, gender, age, fare]],
            columns=["Pclass", "Sex", "Age", "Fare"]
        )

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0]
        survival_chance = probability[list(model.classes_).index(1)]

        st.metric("Survival Probability", f"{survival_chance:.1%}")

        if prediction == 1:
            st.success("The model predicts the passenger may survive.")
        else:
            st.warning("The model predicts the passenger may not survive.")

    except FileNotFoundError:
        st.error("Model file is missing.")

st.caption("This is an educational project based on historical Titanic data.")