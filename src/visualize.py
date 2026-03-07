import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import random
from torch.utils.data import DataLoader
from torchvision.models import deeplabv3_resnet50
import torch.nn as nn
import cv2
from PIL import Image
import sys
sys.path.append('..')

from src.dataset import DesertDataset, CLASS_COLORS, CLASS_NAMES
from utils.augment import get_val_transforms
from utils.metrics import compute_iou

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_CLASSES = 10
CHECKPOINT_PATH = 'outputs/checkpoints/best_model.pth'

def colorize_mask(mask_array):
    h, w = mask_array.shape
    rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in CLASS_COLORS.items():
        rgb_mask[mask_array == class_id] = color
    
    return rgb_mask

def create_legend():
    legend_patches = []
    for class_id, color in CLASS_COLORS.items():
        patch = mpatches.Patch(color=np.array(color)/255.0, label=CLASS_NAMES[class_id])
        legend_patches.append(patch)
    return legend_patches

def create_training_curve():
    log_path = 'outputs/logs/training_log.csv'
    if not os.path.exists(log_path):
        print("No training log found")
        return
    
    df = pd.read_csv(log_path)
    
    plt.figure(figsize=(12, 8), facecolor='#1a1a1a')
    ax = plt.gca()
    ax.set_facecolor('#1a1a1a')
    
    # Loss plot
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(df['epoch'], df['loss'], color='#FF6B6B', linewidth=2, marker='o', markersize=4)
    ax1.set_ylabel('Loss', color='white', fontsize=12)
    ax1.set_title('Training Loss', color='white', fontsize=14)
    ax1.tick_params(colors='white')
    ax1.grid(True, alpha=0.2, color='white')
    for spine in ax1.spines.values():
        spine.set_edgecolor('white')
    
    # mIoU plot
    ax2 = plt.subplot(2, 1, 2)
    ax2.plot(df['epoch'], df['val_miou'], color='#4ECDC4', linewidth=2, marker='o', markersize=4)
    ax2.plot(df['epoch'], df['best_miou'], color='#95E77E', linewidth=2, linestyle='--', alpha=0.7)
    ax2.set_ylabel('mIoU (%)', color='white', fontsize=12)
    ax2.set_xlabel('Epoch', color='white', fontsize=12)
    ax2.set_title('Validation mIoU', color='white', fontsize=14)
    ax2.tick_params(colors='white')
    ax2.grid(True, alpha=0.2, color='white')
    for spine in ax2.spines.values():
        spine.set_edgecolor('white')
    
    plt.tight_layout()
    plt.savefig('outputs/results/training_curve.png', dpi=200, facecolor='#1a1a1a')
    plt.close()
    print("Training curve saved to outputs/results/training_curve.png")

def main():
    print("Loading model for visualization...")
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
    
    # Pick 6 random images
    indices = random.sample(range(len(val_dataset)), min(6, len(val_dataset)))
    
    # Create visualization
    fig, axes = plt.subplots(6, 3, figsize=(15, 20))
    fig.patch.set_facecolor('#1a1a1a')
    
    for i, idx in enumerate(indices):
        image, mask = val_dataset[idx]
        
        # Get prediction
        with torch.no_grad():
            input_tensor = image.unsqueeze(0).to(DEVICE)
            output = model(input_tensor)
            pred_mask = output['out'].argmax(1).squeeze().cpu().numpy()
        
        # Convert tensors back to numpy
        image_np = image.permute(1, 2, 0).numpy()
        image_np = (image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
        image_np = (image_np * 255).astype(np.uint8)
        
        mask_np = mask.numpy()
        gt_colorized = colorize_mask(mask_np)
        pred_colorized = colorize_mask(pred_mask)
        
        # Calculate IoU
        iou_result = compute_iou(pred_mask, mask_np, NUM_CLASSES)
        miou = iou_result['mean_iou'] * 100
        
        # Plot
        axes[i, 0].imshow(image_np)
        axes[i, 0].set_title('Original Image', color='white', fontsize=12)
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(gt_colorized)
        axes[i, 1].set_title('Ground Truth', color='white', fontsize=12)
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_colorized)
        axes[i, 2].set_title(f'Prediction (mIoU: {miou:.1f}%)', color='white', fontsize=12)
        axes[i, 2].axis('off')
    
    # Add legend at bottom
    legend_patches = create_legend()
    fig.legend(handles=legend_patches, loc='lower center', ncol=5, 
               facecolor='#1a1a1a', edgecolor='white', labelcolor='white')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.1)
    plt.savefig('outputs/results/visualization.png', dpi=200, facecolor='#1a1a1a')
    plt.close()
    
    print("Visualization saved to outputs/results/visualization.png")
    
    # Create training curve
    try:
        import pandas as pd
        create_training_curve()
    except ImportError:
        print("Pandas not available, skipping training curve")

if __name__ == '__main__':
    main()
