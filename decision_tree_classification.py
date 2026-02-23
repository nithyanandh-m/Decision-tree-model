import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def run_classification():
    data = pd.read_csv("data/dataset.csv")

    X = data.drop("Buy", axis=1)
    y = data["Buy"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,              # Pre-pruning
        min_samples_split=2,
        random_state=42
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("\n--- Classification Results ---")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return clf, X_train, y_train, X.columns
