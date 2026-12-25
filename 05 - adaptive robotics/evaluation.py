import numpy as np
from knn import predict_terrain
from data import speed, power, terrain, X_terrain
from regression import train_regression, predicted_power
from regression import train_multiple_regression, predicted_power_terrain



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










