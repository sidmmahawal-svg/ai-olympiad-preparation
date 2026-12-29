import numpy as np
from models.knn import predict_terrain
from models.regression import predicted_power, train_regression, train_multiple_regression, predicted_power_terrain
from data import X_terrain, terrain, speed, power

# Simulating incoming sensor measurements
reading = np.array([0.85, 0.28])

# Identifying the terrain the robot is travelling on
predicted_terrain = predict_terrain(reading, 3, X_terrain,terrain)
print(predicted_terrain)

# Starting conditions for the robot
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

# Now accounting for the extra power needed on different surfaces
coefficients, baseline, terrain_order = train_multiple_regression(speed, power, terrain)
# Checking what the model actually learnt
print(coefficients)
print(baseline)
print(terrain_order)

print(predicted_power_terrain(0.6, predicted_terrain, coefficients, baseline, terrain_order))
# Starting at the same speed to keep the comparison fair
adaptive_speed = 0.6
adaptive_power = predicted_power_terrain(adaptive_speed, predicted_terrain, coefficients, baseline, terrain_order)
# Backing off the speed until we're within the power budget
while adaptive_speed > 0.2 and adaptive_power > power_budget:
    adaptive_speed -= 0.1

    if adaptive_speed <= 0.2:
        adaptive_speed = 0.2

    adaptive_power = predicted_power_terrain(adaptive_speed, predicted_terrain, coefficients, baseline, terrain_order)

# Seeing how the terrain-aware controller went
print("Adaptive speed:", adaptive_speed)
print("Adaptive power:", adaptive_power)



if adaptive_power > power_budget:
    print("Cannot proceed")
else:
    print("Safe to proceed")











