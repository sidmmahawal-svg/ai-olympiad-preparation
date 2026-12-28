import numpy as np
# lowkey qda is basically lda but instead of forcing every terrain
# to share the same covariance matrix we give each terrain its own.
# this accounts for the diff spreads and correlations between sensor
# readings for each terrain. since the covariance isnt shared anymore
# we cant cancel out the squared terms like we did in lda, hence
# we get a quadratic decision boundary instead of a linear one.
# more flexible but also more prone to overfitting with barely any data.


def train_qda(X, y):
    classes = np.unique(y)
    mean = []
    prior_probability = []
    covariance = []

    for surface in classes:
        X_class = X[y == surface]
        mean.append(np.mean(X_class, axis=0))
        prior_probability.append(len(X_class) / len(X))

        centered = X_class - np.mean(X_class, axis=0)
        class_covariance = (centered.T@centered)/(len(X_class)-1)

        for j in range(X.shape[1]):
             class_covariance[j,j] += 0.000001

        covariance.append(class_covariance)

    # heard converting these lists to numpy arrays could be useful
    # for something called vectorised operations later on, so might as well
    return np.array(mean), np.array(prior_probability), np.array(covariance), classes




def predict_qda(X, means, priors, covariance, classes):
    scores = []

    for i in range(len(classes)):
        centered = X - means[i]

        determinant = np.linalg.det(covariance[i])
        

        print(classes[i], determinant)
        print(np.linalg.inv(covariance[i]))
        score = (-0.5 * np.log(determinant) -0.5 * np.sum((centered @ np.linalg.inv(covariance[i])) * centered,axis=1)+ np.log(priors[i]))
        scores.append(score)

    return classes[np.argmax(np.array(scores).T, axis=1)]







