import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import pandas as pd

def visualize_tree(clf, feature_names):
    plt.figure(figsize=(16, 8))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True
    )
    plt.title("Decision Tree Visualization")
    plt.show()


def feature_importance(clf, feature_names):
    importance = clf.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    print("\n--- Feature Importance ---")
    print(df)
