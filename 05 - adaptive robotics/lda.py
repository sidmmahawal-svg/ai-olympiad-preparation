import numpy as np

def train_lda(X, y):
    classes = np.unique(y)
    mean = []
    prior_probability = []
    covariance = np.zeros((X.shape[1], X.shape[1]))

    for surface in classes:
        X_class = X[y == surface]
        mean.append(np.mean(X_class, axis=0))
        prior_probability.append(len(X_class) / len(X))
        centered = X_class - np.mean(X_class, axis=0)
        covariance += centered.T @ centered

    covariance = covariance / (len(X) - len(classes))

    return np.array(mean), np.array(prior_probability), covariance, classes


def predict_lda(X, means, priors, covariance, classes):
    scores = []

    for i in range(len(classes)):
        score = (
            X @ np.linalg.inv(covariance) @ means[i]
            - 0.5 * means[i].T @ np.linalg.inv(covariance) @ means[i]
            + np.log(priors[i])
        )

        scores.append(score)

    return classes[np.argmax(np.array(scores).T, axis=1)]