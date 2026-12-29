
import numpy as np



#IMPLEMENTING KNN
#Simulating unfamilar sensor reading the robot hasnt encountered before


def predict_terrain(reading, k,X_terrain,terrain ):
 differences = X_terrain - reading

 squared_differences = differences**2
 squared_distances = np.sum(squared_differences , axis=1)
 distances = (squared_distances)**(1/2)
 sorted_distances = np.argsort(distances)
 nearest_indices = sorted_distances[:k]
 nearest_terrains = terrain[nearest_indices]
 labels, counts = np.unique(nearest_terrains, return_counts=True)

 predicted_terrain = labels[np.argmax(counts)]
 return predicted_terrain #return because print just puts it in the terminal return allows us to use it

