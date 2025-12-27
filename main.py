import pandas as pd
from sklearn.model_selection import train_test_split

from nlp_engine.preprocessing import clean_text
from nlp_engine.vectorization import bow_vectorizer, tfidf_vectorizer
from nlp_engine.models import logistic_regression_model, naive_bayes_model
from nlp_engine.evaluation import evaluate_model
from nlp_engine.visualization import plot_confusion_matrix, plot_model_comparison

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("data/imdb_reviews.csv")

# -------------------------------
# Preprocess Text
# -------------------------------
df["clean_review"] = df["review"].apply(clean_text)

# -------------------------------
# Encode Labels
# -------------------------------
df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_review"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"]
)

# -------------------------------
# Vectorization
# -------------------------------
bow = bow_vectorizer()
tfidf = tfidf_vectorizer()

X_train_bow = bow.fit_transform(X_train)
X_test_bow = bow.transform(X_test)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# -------------------------------
# Models
# -------------------------------
models = {
    "Logistic Regression (BoW)": (
        logistic_regression_model(),
        X_train_bow,
        X_test_bow
    ),
    "Logistic Regression (TF-IDF)": (
        logistic_regression_model(),
        X_train_tfidf,
        X_test_tfidf
    ),
    "Naive Bayes (BoW)": (
        naive_bayes_model(),
        X_train_bow,
        X_test_bow
    ),
    "Naive Bayes (TF-IDF)": (
        naive_bayes_model(),
        X_train_tfidf,
        X_test_tfidf
    )
}

results = {}

print("\nTraining and Evaluating Models...\n")

for model_name, (model, X_tr, X_te) in models.items():
    model.fit(X_tr, y_train)
    metrics = evaluate_model(model, X_te, y_test)
    results[model_name] = metrics

    # Plot confusion matrix
    plot_confusion_matrix(metrics["confusion_matrix"], model_name)

# -------------------------------
# Plot Accuracy Comparison
# -------------------------------
plot_model_comparison(results)
