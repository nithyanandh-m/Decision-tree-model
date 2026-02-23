from sklearn.tree import DecisionTreeClassifier

def post_pruning(clf, X_train, y_train):
    path = clf.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas

    pruned_clf = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=ccp_alphas[1]
    )

    pruned_clf.fit(X_train, y_train)

    print("\nPost-pruning applied using CCP Alpha:", ccp_alphas[1])
    return pruned_clf
