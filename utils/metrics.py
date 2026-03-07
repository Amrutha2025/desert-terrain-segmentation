import numpy as np
import torch

CLASS_NAMES = [
    'Sky','Sand','Rock','Vegetation','Ground',
    'Logs','Flowers','Water','Clutter','Other'
]

def compute_iou(pred_mask, true_mask, num_classes=10):
    ious = []
    for c in range(num_classes):
        pred_c = (pred_mask == c)
        true_c = (true_mask == c)
        if true_c.sum() == 0: 
            continue
        intersection = (pred_c & true_c).sum()
        union = (pred_c | true_c).sum()
        ious.append(intersection / (union + 1e-6))
    return {
        'per_class': ious,
        'mean_iou': np.mean(ious) if ious else 0
    }

def compute_class_weights(dataset, num_classes=10):
    counts = np.zeros(num_classes)
    for i in range(len(dataset)):
        _, mask = dataset[i]
        for c in range(num_classes):
            counts[c] += (mask == c).sum()
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return torch.FloatTensor(weights)
