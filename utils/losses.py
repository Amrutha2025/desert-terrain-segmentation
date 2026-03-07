import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()
    
    def forward(self, preds, targets, num_classes=10):
        preds = F.softmax(preds, dim=1)
        dice_total = 0
        for c in range(num_classes):
            pred_c = preds[:, c]
            target_c = (targets == c).float()
            intersection = (pred_c * target_c).sum()
            dice = (2*intersection + 1e-6) / (pred_c.sum() + target_c.sum() + 1e-6)
            dice_total += dice
        return 1 - dice_total / num_classes

class CombinedLoss(nn.Module):
    def __init__(self, class_weights):
        super(CombinedLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)
        self.dice = DiceLoss()
    
    def forward(self, preds, targets):
        return 0.7*self.ce(preds, targets) + 0.3*self.dice(preds, targets)
