import numpy as np
# lowkey naive bayes is a simpler version of qda cus instead of
# looking at how the sensor features vary together, we assume
# they're independent within each terrain class.
# so we only need the individual variances rather than a whole
# covariance matrix which saves us from all that determinant
# and matrix inverse shi we struggled with in qda.
# less flexible but could generalise better with barely any data
# cus we've got fewer parameters to estimate.


def train_naive_bayes(X, y):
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
             for k in range(X.shape[1]):
                 if j != k:
                     class_covariance[j,k] = 0

        for j in range(X.shape[1]):
             class_covariance[j,j] += 0.000001

        covariance.append(class_covariance)

    
    return np.array(mean), np.array(prior_probability), np.array(covariance), classes




def predict_naive_bayes(X, means, priors, covariance, classes):
    scores = []

    for i in range(len(classes)):
        centered = X - means[i]

        determinant = np.linalg.det(covariance[i])
        

        print(classes[i], determinant)
        print(np.linalg.inv(covariance[i]))
        score = (-0.5 * np.log(determinant) -0.5 * np.sum((centered @ np.linalg.inv(covariance[i])) * centered,axis=1)+ np.log(priors[i]))
        scores.append(score)

    return classes[np.argmax(np.array(scores).T, axis=1)]