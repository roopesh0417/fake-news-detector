# Fake News Detection using Machine Learning

This project, created by **Roopesh H**, uses Natural Language Processing (NLP) and Machine Learning to detect whether a given news article is **real** or **fake**.

---

## Overview

With the rise of misinformation on the internet, it's crucial to develop tools that can help detect fake news. This project leverages a Naive Bayes classifier and TF-IDF vectorization to classify news articles with high accuracy.

---

## Technologies Used

- **Python 3**
- **Pandas**, **NumPy**
- **Scikit-learn** (Multinomial Naive Bayes)
- **NLTK** for text preprocessing
- **Pickle** for model saving
- **Streamlit** for building a simple web interface

---

 ## Project Structure
 FAKE NEWS DETECTOR/
│
├── app.py # Streamlit web app
├── train_and_save_model.py # Model training and saving
├── model.pkl # Trained ML model
├── vectorizer.pkl # TF-IDF vectorizer
├── Fake.csv # Fake news dataset
├── True.csv # Real news dataset
└── README.md # Project documentation

How to Run
1. Clone the repository:
                          git clone https://github.com/roopesh0417/fake-news-detector.git

2. Install the required packages:
                                 pip install -r requirements.txt

3. Train the model:
                   python train_and_save_model.py
4. Run the Streamlit app:
                         streamlit run app.py
5.  # Dataset
This project uses the [Fake and True News dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset) available on Kaggle.  
Download and place `Fake.csv` and `True.csv` in the project directory.

Output Example:
Input: "The Prime Minister announced a new scheme today..."
Output: Real News
Input: "Aliens have landed and are giving interviews..."
Output: Fake News


