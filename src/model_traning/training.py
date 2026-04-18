import pandas as pd
import re
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    return text
df = pd.read_csv("src/data/spam.csv", encoding="latin-1")
df = df.iloc[:, :2]
df.columns = ["label", "message"]

df["message"] = df["message"].apply(clean_text)
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        stop_words="english"
    )),
    ("nb", MultinomialNB(alpha=0.1))
])

model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
pred = (proba > 0.35).astype(int)

print("Accuracy:", accuracy_score(y_test, pred))
print("\nClassification Report:\n")
print(classification_report(y_test, pred))

# 💾 SAVE MODEL
os.makedirs("models", exist_ok=True)

with open("models/spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved")