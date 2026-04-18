# 🧠 Spam Detection System 🚨

A Machine Learning project that classifies text messages as **Spam 🚨** or **Not Spam ✅** using **Natural Language Processing (NLP)** and **Naive Bayes**.

---

## 🚀 Features

* 📩 Detects spam messages with high accuracy
* 🧠 Uses TF-IDF for text feature extraction
* ⚡ Optimized using GridSearchCV
* 🎯 Balanced precision & recall
* 💾 Model saved using Pickle (`.pkl`)
* 🖥️ CLI-based prediction system
* 📊 Confidence score for each prediction

---

## 📊 Model Performance

```
Accuracy: ~98.6%

Class 0 (Ham):
Precision: 0.99
Recall:    1.00
F1-score:  0.99

Class 1 (Spam):
Precision: 0.98
Recall:    0.92
F1-score:  0.95
```

### 🧠 Interpretation

* ✔️ Model correctly identifies most spam messages
* ✔️ Very low false positives
* ⚠️ May miss some modern scam messages (data limitation)

---

## 🏗️ Tech Stack

* Python 🐍
* Scikit-learn
* Pandas
* Regex (text cleaning)

---

## 📁 Project Structure

```
spam_detection/
│
├── src/
│   └── model_traning/
│       └── training.py
│
├── models/
│   └── spam_model.pkl
│
├── spam.py
│
├── src/data/
│   └── spam.csv
│
└── README.md
```

---

## ⚙️ How It Works

### 1. Data Processing

* Load dataset
* Clean text (lowercase, remove symbols)
* Convert labels (`ham → 0`, `spam → 1`)

---

### 2. Feature Extraction

Uses **TF-IDF Vectorizer**:

* `ngram_range = (1,2)` → captures phrases
* `stop_words = english` → removes noise
* `min_df = 1` → keeps rare words

---

### 3. Model

* Algorithm: **Multinomial Naive Bayes**
* Hyperparameter tuning using **GridSearchCV**

Best Parameters:

```
alpha = 0.1
ngram_range = (1,2)
min_df = 1
stop_words = english
```

---

### 4. Prediction Logic

* Model outputs probability (confidence)
* Custom threshold applied:

```
if probability > 0.35 → Spam 🚨
else → Not Spam ✅
```

---

## 🧪 Example

```
Input:  "free money now"
Output: Spam 🚨 (confidence: 0.91)

Input:  "hello bro"
Output: Not Spam ✅ (confidence: 0.02)
```

---

## ⚠️ Limitations

* Trained on SMS dataset (limited domain)
* May not detect:

  * phishing emails
  * modern tech scams
* Needs more diverse data for broader detection

---

## 💡 Future Improvements

* 🌐 Build REST API (Flask / FastAPI)
* 🎨 Create frontend UI
* 🧠 Add deep learning (LSTM / Transformers)
* 📈 Use larger and modern datasets
* 🔍 Add explainability (why message is spam)

---

## 💬 Author

Built by an AI/ML learner exploring real-world machine learning systems 🚀

---

## 🚀 Final Note

> “A model is only as good as the data it learns from — and how well you understand it.”
