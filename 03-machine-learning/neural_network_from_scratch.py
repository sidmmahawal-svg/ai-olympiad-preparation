import numpy as np


# 1. ReLU activation function

def relu(x):
    return np.maximum(0, x)


# 2. Single artificial neuron

def neuron(inputs, weights, bias):
    z = np.dot(inputs, weights) + bias
    return relu(z)


# 3. Layer of multiple neurons

def layer(inputs, weights, biases):
    z = np.dot(weights, inputs) + biases
    return relu(z)


# 4. Combining ReLU functions

def f(x):
    return 3 * (relu(x - 2) - relu(x - 4))


# 5. Mean squared error loss function

def loss(predictions, targets):
    return np.mean((predictions - targets)**2)


def main():
    # 6. Testing a single neuron

    inputs = np.array([2, 3])
    weights = np.array([1, 2])
    bias = -4

    print("Neuron output:", neuron(inputs, weights, bias))


    # 7. Training data

    inputs = np.array([1, 2, 3, 4, 5])
    targets = np.array([2, 4, 6, 8, 10])

    weight = 0.5
    bias = 0.0
    learning_rate = 0.01


    # 8. Training using gradient descent

    for epoch in range(100):

        # Generate predictions
        predictions = weight * inputs + bias

        # Calculate the gradient
        weight_gradient = np.mean(
            2 * (predictions - targets) * inputs
        )

        # Update the weight
        weight = weight - learning_rate * weight_gradient


    # 9. Final results

    predictions = weight * inputs + bias

    print("Final weight:", weight)
    print("Final loss:", loss(predictions, targets))
    print("Final predictions:", predictions)
    print("Targets:", targets)


if __name__ == "__main__":
    main()
