import streamlit as st
import pickle

# Load the trained model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Web app interface
st.title("📰 Fake News Detector")
st.markdown("Paste any news article or headline and check if it's real or fake.")

news_input = st.text_area("Enter News Content Here:", height=200)

if st.button("Check"):
    if news_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        vec = vectorizer.transform([news_input])
        prediction = model.predict(vec)[0]

        if prediction == 1:
            st.error("This is *Fake News*.")
        else:
            st.success("This is *Real News*.")
