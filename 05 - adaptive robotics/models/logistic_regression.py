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
 # Working out how each parameter affects the loss
        intercept_gradient = np.mean(error)
        weight_gradient = (X.T @ error) / len(y)

        # Moving downhill using gradient descent
        weights = weights - learning_rate * weight_gradient
        intercept = intercept - learning_rate * intercept_gradient

    return weights, intercept, losses



def softmax(z):
    z = z - np.max(z)
    return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
#Plotting the binary cross entropy 


#Predicting new observations

def predict_gravel(X, weights, intercept):
    z = X @ weights + intercept
    return sigmoid(z)

def multiclass_cross_entropy(actual, predicted):
    predicted = np.clip(predicted, 1e-10, 1)
    loss_per_observation = -np.sum(actual * np.log(predicted), axis=1)
    return np.mean(loss_per_observation)



def train_multiclass(X, y, learning_rate, epochs):
    feature_number = X.shape[1]
    classes = np.unique(y)
    class_number = len(classes)

    weights = np.zeros((feature_number, class_number))
    intercepts = np.zeros(class_number)
    losses = []

    actual = np.zeros((len(y), class_number))

    for i in range(class_number):
        actual[:, i] = (y == classes[i]).astype(int)

    for epoch in range(epochs):
        z = X @ weights + intercepts
        predicted = softmax(z)

        loss = multiclass_cross_entropy(actual, predicted)
        losses.append(loss)

        error = predicted - actual

        weight_gradient = (X.T @ error) / len(y)
        intercept_gradient = np.mean(error, axis=0)

        weights = weights - learning_rate * weight_gradient
        intercepts = intercepts - learning_rate * intercept_gradient

    return weights, intercepts, classes, losses


def predict_multiclass(X, weights, intercepts, classes):
    z = X @ weights + intercepts
    probabilities = softmax(z)
    class_indices = np.argmax(probabilities, axis=1)
    return classes[class_indices]
    


