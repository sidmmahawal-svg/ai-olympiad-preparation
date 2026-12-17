import numpy as np
from data import data, terrain, power

#POWER CONSUMPTION

#Finding which features were recorded on gravel
gravel_mask = terrain == "gravel"
print(gravel_mask)

#Applying the mask to power rather than the entire dataset 
gravel_power = power[gravel_mask]
print(gravel_power)

#Comparing average power consumption across different terrains 
surfaces = ["smooth", "carpet", "gravel"]
for surface in surfaces:
    mask = terrain == surface
    surface_power =power[mask]
    print(surface_power,np.mean(surface_power), surface)
    print(f"{surface}: {np.mean(surface_power)} W")


#Identifying high power consumption

#Identifying instances when 4W budgets exceeded
high_power_mask = power > 4
high_power_data = data[high_power_mask]

print(high_power_data)

