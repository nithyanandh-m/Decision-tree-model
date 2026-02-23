import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def run_regression():
    data = pd.read_csv("data/dataset.csv")

    X = data.drop("Income", axis=1)
    y = data["Income"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg = DecisionTreeRegressor(
        max_depth=5,              # Pre-pruning
        min_samples_leaf=2,
        random_state=42
    )

    reg.fit(X_train, y_train)

    predictions = reg.predict(X_test)

    print("\n--- Regression Results ---")
    print("Mean Squared Error:", mean_squared_error(y_test, predictions))
