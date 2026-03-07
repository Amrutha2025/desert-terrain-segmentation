import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import torch

CLASS_MAP = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    7: 5,
}

CLASS_NAMES = [
    'Sky','Sand','Rock','Vegetation','Ground',
    'Logs','Flowers','Water','Clutter','Other'
]

CLASS_COLORS = {
    0:(135,206,235),  # Sky - light blue
    1:(194,178,128),  # Sand - tan
    2:(128,128,128),  # Rock - gray
    3:(34,139,34),    # Vegetation - green
    4:(139,90,43),    # Ground - brown
    5:(101,67,33),    # Logs - dark brown
    6:(255,105,180),  # Flowers - pink
    7:(0,191,255),    # Water - cyan
    8:(255,69,0),     # Clutter - red
    9:(200,200,200)   # Other - light gray
}

def remap_mask(mask, class_map):
    new_mask = np.zeros_like(mask)
    for old_id, new_id in class_map.items():
        new_mask[mask == old_id] = new_id
    return new_mask

class DesertDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.image_dir = os.path.join(root_dir, split, 'images')
        self.mask_dir = os.path.join(root_dir, split, 'masks')
        self.images = sorted([
            f for f in os.listdir(self.image_dir)
            if f.endswith(('.jpg','.png','.jpeg'))
        ])
        self.transform = transform
        self.split = split

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.split != 'test':
            mask_path = os.path.join(self.mask_dir, self.images[idx].replace('.jpg', '.png'))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = remap_mask(mask, CLASS_MAP)
            
            if self.transform:
                image, mask = self.transform(image, mask)
            
            return image, mask.long()
        else:
            if self.transform:
                image = self.transform(image)
            
            return image, self.images[idx]
