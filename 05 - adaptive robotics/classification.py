import numpy as np
from data import X_terrain, terrain, speed, power
from models.logistic_regression import train_logistic, predict_probability




#Refreshing memory of key functions 
terrain_types = np.unique(terrain)
test_indices = []
for surface in terrain_types:
    te_indices = np.where(terrain == surface)[0]
    test_indices.append(te_indices[-1])


training_indices = []
for index in range(len(terrain)):
    if index not in test_indices:
        training_indices.append(index)

X_test = X_terrain[test_indices]
X_train = X_terrain[training_indices]

terrain_train = terrain[training_indices]
terrain_test = terrain[test_indices]

speed_train = speed[training_indices]
speed_test = speed[test_indices]



gravel_mask = terrain == "gravel"
y = gravel_mask.astype(int)

y_train = y[training_indices]
y_test = y[test_indices]

weights, intercept, losses = train_logistic(X_train, y_train, 0.1, 2000)

print("Initial loss:", losses[0])
print("Final loss:", losses[-1])
print("Weights:", weights)
print("Intercept:", intercept)

test_probabilities = predict_probability(X_test, weights, intercept)

test_predictions = (test_probabilities >= 0.5).astype(int)

accuracy = np.mean(test_predictions == y_test)

print("Test probabilities:", test_probabilities)
print("Predicted labels:", test_predictions)
print("Actual labels:", y_test)
print("Accuracy:", accuracy)


#
model = LogisticRegression(max_iter=2000)

model.fit(X_train, terrain_train)

probabilities = predict_gravel(X_test, weights, intercept)

def predict_multiclass(X, weights, intercepts, classes):
    z = X @ weights + intercepts
    probabilities = softmax(z)
    indices = np.argmax(probabilities, axis=1)

    return classes[indices], probabilities



