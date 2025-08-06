import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load the datasets
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

# Label the data
fake["label"] = 1  # Fake
real["label"] = 0  # Real

# Combine and shuffle
df = pd.concat([fake, real]).sample(frac=1).reset_index(drop=True)
df = df[["text", "label"]]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Evaluate
print("Accuracy:", accuracy_score(y_test, model.predict(X_test_vec)))
print(classification_report(y_test, model.predict(X_test_vec)))

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
