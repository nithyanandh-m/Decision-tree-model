import numpy as np

def entropy(y):
    values, counts = np.unique(y, return_counts=True)
    probabilities = counts / counts.sum()
    entropy_value = -np.sum(probabilities * np.log2(probabilities))
    return entropy_value


def gini(y):
    values, counts = np.unique(y, return_counts=True)
    probabilities = counts / counts.sum()
    gini_value = 1 - np.sum(probabilities ** 2)
    return gini_value


if __name__ == "__main__":
    y_sample = np.array([1, 1, 0, 0, 1, 0])
    print("Entropy:", entropy(y_sample))
    print("Gini Index:", gini(y_sample))
