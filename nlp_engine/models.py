from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def logistic_regression_model():
    return LogisticRegression(
        max_iter=1000,
        n_jobs=-1
    )


def naive_bayes_model():
    return MultinomialNB()
