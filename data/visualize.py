from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import torch

statistics = {
    "mean": {
        "S2L1C": [2357.090, 2137.398, 2018.799, 2082.998, 2295.663, 2854.548, 3122.860, 3040.571, 3306.491, 1473.849,
                  506.072, 2472.840, 1838.943],
        "S2L2A": [1390.461, 1503.332, 1718.211, 1853.926, 2199.116, 2779.989, 2987.025, 3083.248, 3132.235, 3162.989,
                  2424.902, 1857.665],
        "S2RGB": [110.349, 99.507, 75.843],
        "S1GRD": [-12.577, -20.265],
        "S1RTC": [-10.93, -17.329],
        "NDVI": [0.327],
        "DEM": [651.663],
    },
    "std": {
        "S2L1C": [1673.639, 1722.641, 1602.205, 1873.138, 1866.055, 1779.839, 1776.496, 1724.114, 1771.041, 1079.786,
                  512.404, 1340.879, 1172.435],
        "S2L2A": [2131.157, 2163.666, 2059.311, 2152.477, 2105.179, 1912.773, 1842.326, 1893.568, 1775.656, 1814.907,
                  1436.282, 1336.155],
        "S2RGB": [69.905, 53.708, 53.378],
        "S1GRD": [5.179, 5.872],
        "S1RTC": [4.391, 4.459],
        "NDVI": [0.322],
        "DEM": [928.168]
    }
}

COLORS = ['#000000', '#FF0000', '#00FF00', '#0000FF', '#FFFF00', 
               '#FF00FF', '#00FFFF', '#FFA500', '#800080', '#FFC0CB']
LABELS = ['NoData',     'Water',        'Trees',    'F-Vegetation', 'Crops',
            'BuiltArea',  'BareGround',   'SnowIce',  'Clouds',       'Rangeland']

CMAP = ListedColormap(COLORS)

def normalize(img,mean,std):
    for i in range(img.shape[0]):
        min_value = mean[i] - 2 * std[i]
        max_value = mean[i] + 2 * std[i]
        img[i] = (img[i] - min_value) / (max_value - min_value) * 255.0
        img[i] = np.clip(img[i], 0, 255).astype(np.uint8)
    return img

def get_s2_img(data: np.array):
    """
    Prepare S2 image for plotting.
    If data has 3 bands, return as-is.
    Otherwise, select bands 3,2,1 (B4,B3,B2) and normalize using statistics.
    """
    if data.shape[0] == 3:
        rgb = data
        return np.transpose(rgb, (1, 2, 0))
    
    # Select bands 3,2,1 for RGB (adjust indices if needed)
    rgb = data[[3, 2, 1], :, :]  # shape: (3, H, W)
   
    mean = statistics['mean']['S2L2A'][1:4][::-1] # shape: (3,)
    std = statistics['std']['S2L2A'][1:4][::-1]    # shape: (3,)

    rgb = normalize(rgb,mean,std)
    return np.transpose(rgb, (1, 2, 0))

def get_s1_img(data: np.array):
    """
    Prepare S1 image for plotting.
    Normalize each band using mean and std from statistics.
    """
    mean = statistics['mean']['S1RTC']  # shape: (number of S1 bands,)
    std = statistics['std']['S1RTC']
    
    # # Normalize each band
    img = normalize(data,mean,std)
    return img[1]
