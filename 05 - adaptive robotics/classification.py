import numpy as np
from data import X_terrain, terrain, speed, power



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

