import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, model_name):
    """
    Plot confusion matrix heatmap.
    """
    plt.figure(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"]
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix – {model_name}")
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results):
    """
    Plot bar chart comparing model accuracies.
    """
    model_names = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in model_names]

    plt.figure(figsize=(8, 4))
    sns.barplot(x=model_names, y=accuracies)
    plt.ylabel("Accuracy")
    plt.xlabel("Model")
    plt.title("Model Accuracy Comparison")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()
