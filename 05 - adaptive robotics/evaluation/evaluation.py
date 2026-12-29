import numpy as np
from models.knn import predict_terrain
from data import speed, power, terrain, X_terrain
from models.regression import train_regression, predicted_power
from models.regression import train_multiple_regression, predicted_power_terrain
from models.logistic_regression import train_multiclass, predict_multiclass
from models.lda import train_lda, predict_lda
from models.qda import train_qda, predict_qda
from models.naive_bayes import train_naive_bayes, predict_naive_bayes




#Initialising Terrain types and test indices list
terrain_types = np.unique(terrain)
test_indices = []

for surface in terrain_types:
    indices = np.where(terrain == surface)[0]
    test_indices.append(indices[-1])


#Creating training indices list
gravel_indices = np.where(terrain == "gravel")[0]
train_indices = []

for index in range(len(terrain)):
    if index in range(len(terrain)) and index not in test_indices:
        train_indices.append(index)


X_train = X_terrain[train_indices]
terrain_train = terrain[train_indices]

X_test = X_terrain[test_indices]
terrain_test = terrain[test_indices]


# Going through each test reading and getting KNN to predict the terrain
# Checking it against the actual terrain and counting how many it gets right
correct = 0
for i in range(len(X_test)):
    prediction = predict_terrain(X_test[i], 3, X_train, terrain_train)
    if prediction == terrain_test[i]:
        correct += 1


accuracy = correct*100 / len(X_test)
print(f"KNN accuracy: {accuracy:.2f}%")








print(train_indices)
print(test_indices)

        
#Evaluating Model using Mean Squared Error

speed_train = speed[train_indices]
speed_test = speed[test_indices]
power_train = power[train_indices]
power_test = power[test_indices]

# Testing it on speeds it hasn't seen yet otherwise we are just letting the bloke mark his own exam

slope, intercept = train_regression(speed_train, power_train)
power_predictions = predicted_power(speed_test, slope, intercept)
mse = np.mean((power_predictions - power_test)**2)
print("Simple regression MSE:", mse)


coefficients, baseline, terrain_order = train_multiple_regression(speed_train, power_train, terrain_train)

adaptive_predictions = []

for i in range(len(power_test)):
    prediction = predicted_power_terrain(speed_test[i], terrain_test[i], coefficients, baseline, terrain_order)
    adaptive_predictions.append(prediction)


adaptive_mse = np.mean((adaptive_predictions - power_test)**2)
print("Adaptive MSE:", adaptive_mse)
improvement = (mse - adaptive_mse) * 100 / mse

simple_residuals = power_test - power_predictions 
adaptive_residuals = power_test - adaptive_predictions
print("Simple residuals:", simple_residuals)
print("Adaptive residuals:", adaptive_residuals)
print("Terrain:", terrain_test)


# Seeing how the whole thing performs when we stop spoon-feeding it the terrain
pipeline_predictions = []

for i in range(len(X_test)):
    predicted_terrain = predict_terrain(X_test[i], 3, X_train, terrain_train)
    power_prediction = predicted_power_terrain(speed_test[i], predicted_terrain,coefficients,baseline, terrain_order)
    pipeline_predictions.append(power_prediction)


pipeline_mse = np.mean((power_test - pipeline_predictions)**2)
print("Pipeline MSE:", pipeline_mse)



weights, intercepts, classes, losses = train_multiclass(X_train, terrain_train, 0.01, 1000)
print("Initial multiclass loss:", losses[0])
print("Final multiclass loss:", losses[-1])


logistic_predictions = predict_multiclass(X_test, weights, intercepts, classes)
print("Logistic predictions:", logistic_predictions)
print("Actual terrain:", terrain_test)
logistic_accuracy = np.sum(logistic_predictions == terrain_test) / len(logistic_predictions) * 100

print(f"Logistic regression accuracy: {logistic_accuracy:.2f}%")


means, priors, covariance, classes = train_lda(X_train, terrain_train)

lda_predictions = predict_lda(X_test, means, priors, covariance, classes)

print("LDA predictions:", lda_predictions)
print("Actual terrain:", terrain_test)

lda_accuracy = np.sum(lda_predictions == terrain_test) / len(lda_predictions) * 100

print(f"LDA accuracy: {lda_accuracy:.2f}%")


means, priors, covariance, classes = train_qda(X_train, terrain_train)

qda_predictions = predict_qda(X_test, means, priors, covariance, classes)

print("QDA predictions:", qda_predictions)
print("Actual terrain:", terrain_test)

qda_accuracy = np.sum(qda_predictions == terrain_test) / len(qda_predictions) * 100

print(f"QDA accuracy: {qda_accuracy:.2f}%")

means, priors, covariance, classes = train_naive_bayes(X_train, terrain_train)

bayes_predictions = predict_naive_bayes(X_test, means, priors, covariance, classes)

print("Naive Bayes predictions:", bayes_predictions)
print("Actual terrain:", terrain_test)

bayes_accuracy = np.sum(bayes_predictions == terrain_test) / len(bayes_predictions) * 100

print(f"Naive Bayes accuracy: {bayes_accuracy:.2f}%")









