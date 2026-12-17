import numpy as np

# Columns:
# Vibration, wheel slip, speed, power

data = np.array([
    [0.12, 0.04, 0.2, 1.9],
    [0.16, 0.05, 0.4, 2.5],
    [0.20, 0.06, 0.6, 3.5],
    [0.25, 0.07, 0.8, 4.1],

    [0.32, 0.13, 0.2, 2.5],
    [0.38, 0.15, 0.4, 3.5],
    [0.44, 0.18, 0.6, 4.1],
    [0.50, 0.20, 0.8, 5.1],

    [0.75, 0.24, 0.2, 3.5],
    [0.85, 0.28, 0.4, 4.1],
    [0.95, 0.30, 0.6, 5.1],
    [1.05, 0.34, 0.8, 5.7]
])

terrain = np.array([
    "smooth", "smooth", "smooth", "smooth",
    "carpet", "carpet", "carpet", "carpet",
    "gravel", "gravel", "gravel", "gravel"
])
#Checking the number of observations and features we own 
print(data.shape)

#seperating measurements for individual work 
vibration = data[:,0]
wheel_slip = data[:,1]
speed = data[:,2]
power = data[:,3]


# only using vibration and wheel slip for terrain classification
X_terrain = data[:,0:2]

# Getting all terrain types so I dont have to hardcode new ones later
terrain_types = np.unique(terrain)
