import numpy as np
from knn import predict_terrain
from regression import predicted_power, train_regression, train_multiple_regression
from data import X_terrain, terrain, speed, power

# Simulating incoming sensor measurements
reading = np.array([0.41, 0.17])



# Identifying the terrain the robot is travelling on
predicted_terrain = predict_terrain(reading, 3, X_terrain,terrain)
print(predicted_terrain)

target_speed = 0.6
power_budget = 4
# Training the power model once before predicting shi
slope, intercept = train_regression(speed, power)


estimated_power = predicted_power(target_speed,slope,intercept)

# Originally tried checking the minimum speed through power

# while estimated_power > power_budget:
#     if estimated_power <= predicted_power(0.2):
#         break
#     target_speed -= 0.1
#     estimated_power = predicted_power(target_speed)

# Checking speed directly so this still works when I move to
# nonlinear models, saves me a headache further down the track
# Making sure the speed doesnt dip below 0.2

while estimated_power > power_budget and target_speed > 0.2:
    target_speed = target_speed - 0.1

    if target_speed < 0.2:
        target_speed = 0.2

    estimated_power = predicted_power(target_speed, slope, intercept)

print("Final speed:", target_speed)
print("Estimated power:", estimated_power)


coefficients, baseline, terrain_order = train_multiple_regression(speed, power, terrain)

print(coefficients)
print(baseline)
print(terrain_order)







