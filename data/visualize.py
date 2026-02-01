from torchvision.transforms.functional import to_pil_image
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import torch
from terramesh import statistics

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
