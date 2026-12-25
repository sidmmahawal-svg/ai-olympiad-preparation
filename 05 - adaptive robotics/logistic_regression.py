import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_probability(X, weights, intercept):
     z = intercept + X @ weights
    return sigmoid(z)


def binary_cross_entropy(actual, predicted):
    predicted = np.clip(predicted, 0.000001, 0.999999)

    return -np.mean(actual * np.log(predicted) + (1 - actual) * np.log(1 - predicted))



def train_logistic(X, y, learning_rate, epochs):

    weight_number = X.shape[1]
    weights = np.zeros(weight_number)
    intercept = 0.0

    losses = []

    for epoch in range(epochs):

        predicted = predict_probability(X, weights, intercept)

        loss = binary_cross_entropy(y, predicted)
        losses.append(loss)

        error = predicted - y
