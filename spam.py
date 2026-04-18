import pickle
import re

MODEL_PATH = "models/spam_model.pkl"
THRESHOLD = 0.30

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9 ]', ' ', text)
    return text

def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

def predict(model, text):
    text = clean_text(text)
    prob = model.predict_proba([text])[0][1]
    return prob, (1 if prob > THRESHOLD else 0)

def main():
    model = load_model()

    while True:
        msg = input("Enter message: ").strip()

        if msg.lower() == "exit":
            print("bye")
            break

        prob, result = predict(model, msg)

        label = "Spam" if result == 1 else "Not Spam"
        print(f"{label} (confidence: {prob:.2f})\n")

if __name__ == "__main__":
    main()