import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader
from torchvision.models import deeplabv3_resnet50
import torch.nn as nn
import sys
sys.path.append('..')

from src.dataset import DesertDataset
from utils.augment import get_val_transforms
from utils.metrics import compute_iou, CLASS_NAMES

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_CLASSES = 10
CHECKPOINT_PATH = 'outputs/checkpoints/best_model.pth'

def main():
    print("Loading model...")
    model = deeplabv3_resnet50(pretrained=True)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    
    if os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
        print("Model loaded successfully")
    else:
        print(f"No checkpoint found at {CHECKPOINT_PATH}")
        return
    
    model = model.to(DEVICE)
    model.eval()
    
    # Validation dataset
    val_dataset = DesertDataset('dataset', split='val', transform=get_val_transforms())
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    print(f"Evaluating on {len(val_dataset)} validation images...")
    
    # Evaluate
    all_ious = []
    per_class_ious = {i: [] for i in range(NUM_CLASSES)}
    
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            outputs = model(images)
            pred_masks = outputs['out'].argmax(1).cpu().numpy()[0]
            true_masks = masks.cpu().numpy()[0]
            
            iou_result = compute_iou(pred_masks, true_masks, NUM_CLASSES)
            all_ious.append(iou_result['mean_iou'])
            
            # Per-class IoU
            for c in range(NUM_CLASSES):
                pred_c = (pred_masks == c)
                true_c = (true_masks == c)
                if true_c.sum() > 0:
                    intersection = (pred_c & true_c).sum()
                    union = (pred_c | true_c).sum()
                    class_iou = intersection / (union + 1e-6)
                    per_class_ious[c].append(class_iou)
    
    # Calculate mean per-class IoU
    mean_per_class = []
    print("\n" + "="*50)
    print(f"{'Class':<12} {'IoU':<8} {'Grade':<8}")
    print("="*50)
    
    for i, class_name in enumerate(CLASS_NAMES):
        if per_class_ious[i]:
            mean_iou = np.mean(per_class_ious[i]) * 100
            mean_per_class.append(mean_iou)
            
            if mean_iou > 70:
                grade = "✅ Good"
            elif mean_iou >= 40:
                grade = "⚠️  OK"
            else:
                grade = "❌ Poor"
            
            print(f"{class_name:<12} {mean_iou:>7.1f}% {grade}")
        else:
            mean_per_class.append(0)
            print(f"{class_name:<12} {'N/A':>7} {'❌ Poor'}")
    
    print("="*50)
    print(f"{'MEAN IoU:':<12} {np.mean(all_ious)*100:>7.1f}%")
    print("="*50)
    
    # Create bar chart
    os.makedirs('outputs/results', exist_ok=True)
    
    plt.figure(figsize=(12, 6), facecolor='#1a1a1a')
    ax = plt.gca()
    ax.set_facecolor('#1a1a1a')
    
    colors = ['#87CEEB', '#C2B280', '#808080', '#228B22', '#8B5A2B', 
              '#654321', '#FF69B4', '#00BFFF', '#FF4500', '#C8C8C8']
    
    bars = plt.bar(CLASS_NAMES, mean_per_class, color=colors)
    plt.title('Per-Class IoU Scores', color='white', fontsize=16, pad=20)
    plt.ylabel('IoU (%)', color='white', fontsize=12)
    plt.xlabel('Terrain Class', color='white', fontsize=12)
    plt.ylim(0, 100)
    
    # Style
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('white')
    ax.grid(True, alpha=0.2, color='white')
    
    # Add value labels on bars
    for bar, value in zip(bars, mean_per_class):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{value:.1f}%', ha='center', va='bottom', color='white', fontsize=10)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('outputs/results/class_iou.png', dpi=200, facecolor='#1a1a1a')
    plt.close()
    
    print(f"\nResults saved to outputs/results/class_iou.png")

if __name__ == '__main__':
    main()
