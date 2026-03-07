import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
try:
    from torchvision.models import deeplabv3_resnet50
except ImportError:
    from torchvision.models.segmentation import deeplabv3_resnet50
from tqdm import tqdm
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import DesertDataset
from utils.augment_simple import get_train_transforms, get_val_transforms
from utils.losses import CombinedLoss
from utils.metrics import compute_class_weights

# CONFIG - FAST DEMO VERSION
DATA_ROOT = 'dataset'
EPOCHS = 3  # Reduced from 50
BATCH_SIZE = 2  # Reduced from 4
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_CLASSES = 10
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CHECKPOINT_DIR = 'outputs/checkpoints'
LOG_DIR = 'outputs/logs'

def main():
    print(f"Training on: {DEVICE}")
    
    # Create directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Datasets and DataLoaders - FAST VERSION
    train_dataset = torch.utils.data.Subset(DesertDataset(DATA_ROOT, split='train', transform=get_train_transforms()), range(20))  # Only 20 images
    val_dataset = torch.utils.data.Subset(DesertDataset(DATA_ROOT, split='val', transform=get_val_transforms()), range(10))  # Only 10 images
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Class weights
    class_weights = compute_class_weights(train_dataset, NUM_CLASSES)
    class_weights = class_weights.to(DEVICE)
    
    # Model
    model = deeplabv3_resnet50(pretrained=True)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model = model.to(DEVICE)
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Loss
    criterion = CombinedLoss(class_weights)
    
    # Training loop
    best_miou = 0.0
    training_log = []
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
        for images, masks in pbar:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs['out'], masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        # Validation
        model.eval()
        val_ious = []
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                outputs = model(images)
                pred_masks = outputs['out'].argmax(1).cpu().numpy()
                true_masks = masks.cpu().numpy()
                
                for pred, true in zip(pred_masks, true_masks):
                    from utils.metrics import compute_iou
                    iou_result = compute_iou(pred, true, NUM_CLASSES)
                    val_ious.append(iou_result['mean_iou'])
        
        val_miou = np.mean(val_ious)
        scheduler.step()
        
        # Save best model
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'best_model.pth'))
        
        # Save latest model
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'latest_model.pth'))
        
        # Log
        log_entry = {
            'epoch': epoch+1,
            'loss': epoch_loss/len(train_loader),
            'val_miou': val_miou*100,
            'best_miou': best_miou*100
        }
        training_log.append(log_entry)
        
        print(f"Epoch {epoch+1} | Loss: {epoch_loss/len(train_loader):.4f} | mIoU: {val_miou*100:.2f}% | Best: {best_miou*100:.2f}%")
    
    # Save training log
    log_data = {
        'epoch': [entry['epoch'] for entry in training_log],
        'loss': [entry['loss'] for entry in training_log],
        'val_miou': [entry['val_miou'] for entry in training_log],
        'best_miou': [entry['best_miou'] for entry in training_log]
    }
    
    # Write CSV manually
    with open(os.path.join(LOG_DIR, 'training_log.csv'), 'w') as f:
        f.write('epoch,loss,val_miou,best_miou\n')
        for i in range(len(training_log)):
            f.write(f"{training_log[i]['epoch']},{training_log[i]['loss']:.4f},{training_log[i]['val_miou']:.2f},{training_log[i]['best_miou']:.2f}\n")
    print(f"Training complete! Best mIoU: {best_miou*100:.2f}%")

if __name__ == '__main__':
    main()
