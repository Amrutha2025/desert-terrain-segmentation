import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import random

class SimpleAugmentation:
    def __init__(self, is_training=True):
        self.is_training = is_training
        
        if is_training:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.RandomResizedCrop(512, scale=(0.8, 1.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(512),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def __call__(self, image, mask=None):
        # Convert PIL to PIL if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        if mask is not None:
            if isinstance(mask, np.ndarray):
                mask = Image.fromarray(mask)
            
            # Apply same random transforms to both image and mask
            if self.is_training:
                # Random horizontal flip
                if random.random() > 0.5:
                    image = image.transpose(Image.FLIP_LEFT_RIGHT)
                    mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
                
                # Random crop (same for both)
                i, j, h, w = transforms.RandomResizedCrop.get_params(
                    image, scale=(0.8, 1.0), ratio=(1.0, 1.0))
                image = transforms.functional.crop(image, i, j, h, w)
                mask = transforms.functional.crop(mask, i, j, h, w)
                
                # Resize back
                image = transforms.functional.resize(image, (512, 512))
                mask = transforms.functional.resize(mask, (512, 512), interpolation=transforms.InterpolationMode.NEAREST)
            
            # Apply transforms to image only
            image = self.transform(image)
            
            # Convert mask to tensor
            mask = transforms.PILToTensor()(mask).squeeze().long()
            
            return image, mask
        else:
            return self.transform(image)

def get_train_transforms():
    return SimpleAugmentation(is_training=True)

def get_val_transforms():
    return SimpleAugmentation(is_training=False)
