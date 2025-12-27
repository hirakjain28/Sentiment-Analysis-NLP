# 📝 Sentiment Analysis System using Machine Learning

An end-to-end **Natural Language Processing (NLP)** project that performs **sentiment analysis on customer reviews** using classical machine learning techniques.  
The project demonstrates a complete NLP pipeline — from raw text preprocessing to model training, evaluation, and visualization.

---

## 🚀 Project Highlights

- Real-world **text classification** problem
- Complete **NLP pipeline implementation**
- Comparison of **multiple models and vectorization techniques**
- Clean **visualizations** (confusion matrices & accuracy comparison)
- Modular, scalable, and resume-ready codebase

---

## 🧠 Problem Statement

Sentiment analysis is a key NLP task used to understand customer opinions, feedback, and emotions from text data.  
The objective of this project is to **classify text reviews as positive or negative** and to **compare different NLP approaches** to identify the best-performing model.

---

## 📂 Dataset

- **Dataset:** IMDB Movie Reviews
- **Source:** Kaggle
- **Size:** 50,000 reviews
- **Type:** Binary sentiment classification

### Columns
- `review` → Text review
- `sentiment` → `positive` / `negative`

The dataset is **balanced**, making it suitable for fair model comparison.

---

## ⚙️ NLP Pipeline

The project follows a structured, industry-style NLP workflow:

1. **Data Loading**
2. **Text Preprocessing**
   - HTML tag removal
   - Lowercasing
   - Punctuation removal
   - Stopword removal
3. **Vectorization**
   - Bag of Words (BoW)
   - TF-IDF
4. **Model Training**
5. **Evaluation**
6. **Visualization**

---

## 🤖 Models Implemented

The following models are trained and compared:

- Logistic Regression
- Naive Bayes (MultinomialNB)

Each model is evaluated using **both BoW and TF-IDF**, resulting in four model–vectorizer combinations.

---

## 📈 Evaluation Metrics

Models are evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Visualizations are used to make results **clear and interpretable**.

---

## 📊 Visualizations

The project includes graphical analysis using Matplotlib and Seaborn:

- **Confusion Matrix Heatmaps** for each model
- **Bar Chart** comparing model accuracies

These plots help in understanding model behavior beyond raw numbers.

---

## 🏗️ Project Structure

```text
sentiment-analysis-nlp/
│
├── data/
│   └── imdb_reviews.csv
│
├── nlp_engine/
│   ├── preprocessing.py
│   ├── vectorization.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
│
├── main.py
└── README.md
```

---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn
```

### 2️⃣ Download NLTK Stopwords (One-Time)

```python
import nltk
nltk.download('stopwords')
```

### 3️⃣ Run the Project

```bash
python main.py
```

---

## 🧪 Implementation Details

- Classical ML models are used to emphasize **fundamental NLP concepts**
- TF-IDF generally outperforms BoW due to better term weighting
- Logistic Regression with TF-IDF achieves the **best overall performance**
- Modular code structure allows easy extension and experimentation

---

## 📌 Key Learnings

- Importance of text preprocessing in NLP
- Impact of vectorization techniques on model performance
- Comparison of probabilistic vs discriminative models
- Evaluating NLP models using both metrics and visualizations
- Writing clean, modular, and reusable ML code

---

## 🔮 Future Enhancements

- Add ROC curves and AUC comparison
- Include lemmatization and n-grams
- Hyperparameter tuning
- Extend to multi-class sentiment analysis
- Build a simple web or GUI interface

---

## 👤 Author

**Hirak Jain**  
B.Tech – Computer Science & Engineering (Data Science)
3rd Year

---

## ⭐ Acknowledgements

- Kaggle for providing the IMDB dataset  
- Scikit-learn documentation  
- NLTK and open-source Python community  

---

### 📢 Final Note

This project focuses on **building strong NLP fundamentals** and demonstrating how different preprocessing and modeling choices affect performance — a crucial skill in real-world machine learning applications.
