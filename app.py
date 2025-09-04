import streamlit as st
import joblib

st.title("🎬 IMDb Sentiment Classifier (500 sample dataset)")
st.write("Enter a movie review below and see if the model predicts it as Positive or Negative.")

model = joblib.load("models/imdb_model.joblib")

review = st.text_area("Movie Review:")

if st.button("Predict"):
    if review.strip():
        pred = model.predict([review])[0]
        prob = model.predict_proba([review])[0][1]
        st.write(f"**Prediction:** {'Positive ✅' if pred==1 else 'Negative ❌'}")
        st.write(f"**Probability of positive:** {prob:.2f}")
    else:
        st.warning("Please enter some text.")
