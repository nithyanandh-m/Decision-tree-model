from decision_tree_classification import run_classification
from decision_tree_regression import run_regression
from pruning import post_pruning
from visualization import visualize_tree, feature_importance

if __name__ == "__main__":
    print("Predictive Analysis with Decision Trees")

    clf, X_train, y_train, feature_names = run_classification()

    pruned_clf = post_pruning(clf, X_train, y_train)

    visualize_tree(pruned_clf, feature_names)
    feature_importance(pruned_clf, feature_names)

    run_regression()

