import numpy as np
from data import speed, power, terrain, X_terrain


terrain_types = np.unique(terrain)
test_indices = []

for surface in terrain_types:
    indices = np.where(terrain == surface)[0]
    test_indices.append(indices[-1])



gravel_indices = np.where(terrain == "gravel")[0]
train_indices = []

for index in range(len(terrain)):
    if index in range(len(terrain)) and index not in test_indices:
        train_indices.append(index)



print(train_indices)
print(test_indices)

        
