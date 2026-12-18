import numpy as np

def train_regression(speed, power):
    speed_diff = speed - np.mean(speed)
    power_diff = power - np.mean(power)

    slope = np.sum(speed_diff * power_diff) / np.sum(speed_diff**2)
    intercept = np.mean(power) - slope * np.mean(speed)

    return slope, intercept


def predicted_power(velocity,slope, intercept):
    predicted_power= intercept+ slope*velocity
    return predicted_power


def train_multiple_regression(speed, power, terrain):
    terrain_types = np.unique(terrain)

    # Prefer smooth as the baseline but dont assume its always available
    if "smooth" in terrain_types:
        baseline = "smooth"
    else:
        baseline = terrain_types[0]

    terrain_masks = {}

    for surface in terrain_types:
        if surface != baseline:
            terrain_masks[surface] = (terrain == surface).astype(int)

# Putting all the predictors into one matrix
    columns = [np.ones_like(speed), speed]

    for mask in terrain_masks.values():
         columns.append(mask)

    X = np.column_stack(columns)

    # Getting numpy to do the least squares maths for me
# X has all our inputs and power has the actual values we're tryna predict
# Leaving the numerical tolerance on numpy's default for now
# Only grabbing the coefficients with [0] since thats all we need

    coefficients = np.linalg.lstsq(X, power, rcond=None)[0]

    return coefficients, baseline, list(terrain_masks.keys())




def predicted_power_terrain(velocity, surface, coefficients, baseline, terrain_order):
    reading = [1, velocity]
    if surface != baseline and surface not in terrain_order:
        raise ValueError("Unknown terrain")
    
    for terrain in terrain_order:
     if terrain == surface:
        reading.append(1)
     else:
        reading.append(0)

    return np.dot(reading, coefficients)

