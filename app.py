from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from train_model import train_and_save_model

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢")
MODEL_PATH = Path(__file__).parent / "model.joblib"

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to estimate survival using a Logistic Regression model.")

@st.cache_resource
def load_model():
    # Create model.joblib automatically on first run if it is not present.
    if not MODEL_PATH.exists():
        with st.spinner("Preparing the machine-learning model for the first time..."):
            train_and_save_model()
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not prepare or load the model. Check your internet connection and dependencies. Details: {exc}")
    st.stop()

st.subheader("Passenger details")
left, right = st.columns(2)
with left:
    pclass = st.selectbox("Passenger class", [1, 2, 3], index=2)
    sex_label = st.radio("Sex", ["Female", "Male"], horizontal=True)
with right:
    age = st.slider("Age", 1, 80, 30)
    fare = st.number_input("Ticket fare", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

if st.button("Predict survival", type="primary", use_container_width=True):
    sex = 1 if sex_label == "Female" else 0
    passenger = pd.DataFrame(
        [[pclass, sex, age, fare]],
        columns=["pclass", "sex", "age", "fare"],
    )
    try:
        prediction = int(model.predict(passenger)[0])
        probabilities = model.predict_proba(passenger)[0]
        labels = list(model.classes_)
        survival_probability = float(probabilities[labels.index(1)])

        if prediction == 1:
            st.success("Prediction: The passenger is predicted to survive.")
        else:
            st.warning("Prediction: The passenger is predicted not to survive.")
        st.metric("Estimated survival probability", f"{survival_probability * 100:.1f}%")
        st.caption("Educational estimate based on historical Titanic passenger data; not a guarantee.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
