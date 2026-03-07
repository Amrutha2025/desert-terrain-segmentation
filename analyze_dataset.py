import os
import numpy as np
from PIL import Image
import torch
import sys
sys.path.append('.')

from src.dataset import CLASS_MAP, CLASS_NAMES

def analyze_dataset():
    print("🔍 Analyzing Desert Dataset...")
    print("=" * 50)
    
    # Check dataset structure
    splits = ['train', 'val', 'test']
    total_images = 0
    
    for split in splits:
        img_dir = f'dataset/{split}/images'
        if os.path.exists(img_dir):
            img_count = len(os.listdir(img_dir))
            mask_count = len(os.listdir(mask_dir)) if os.path.exists(mask_dir) else 0
            total_images += img_count
            print(f"{split:8}: {img_count:3} images, {mask_count:3} masks")
    
    print(f"\nTotal: {total_images} images")
    
    # Analyze mask values
    print("\n🎨 Analyzing Mask Values...")
    print("-" * 50)
    
    all_unique_values = set()
    sample_masks = []
    
    # Sample 3 masks from training set
    train_masks = os.listdir('dataset/train/masks')[:3]
    
    for mask_file in train_masks:
        mask_path = f'dataset/train/masks/{mask_file}'
        mask = Image.open(mask_path)
        mask_array = np.array(mask)
        unique_values = np.unique(mask_array)
        all_unique_values.update(unique_values)
        sample_masks.append((mask_file, unique_values))
        
        print(f"\n{mask_file}:")
        print(f"  Shape: {mask_array.shape}")
        print(f"  Unique values: {sorted(unique_values)}")
        print(f"  Value count: {len(unique_values)}")
    
    print(f"\n📊 All unique values in dataset: {sorted(all_unique_values)}")
    
    # Check image dimensions
    print("\n📐 Image Dimensions...")
    print("-" * 50)
    
    sample_images = os.listdir('dataset/train/images')[:3]
    for img_file in sample_images:
        img_path = f'dataset/train/images/{img_file}'
        img = Image.open(img_path)
        print(f"{img_file}: {img.size} (width x height)")
    
    # Check mask formats
    print("\n📄 File Formats...")
    print("-" * 50)
    
    mask_files = os.listdir('dataset/train/masks')[:5]
    for mask_file in mask_files:
        mask_path = f'dataset/train/masks/{mask_file}'
        mask = Image.open(mask_path)
        print(f"{mask_file}: {mask.format}, Mode: {mask.mode}")
    
    # Current CLASS_MAP
    print(f"\n🗺️  Current CLASS_MAP:")
    print("-" * 50)
    for old_val, new_val in CLASS_MAP.items():
        print(f"  {old_val:4} -> {new_val}")
    
    # Suggest updated CLASS_MAP
    print(f"\n💡 Suggested Updated CLASS_MAP:")
    print("-" * 50)
    suggested_map = {}
    for i, val in enumerate(sorted(all_unique_values)):
        if i < len(CLASS_NAMES):
            suggested_map[val] = i
            print(f"  {val:4} -> {i} ({CLASS_NAMES[i]})")
        else:
            suggested_map[val] = 9  # Other
            print(f"  {val:4} -> 9 (Other)")
    
    return suggested_map

def update_class_map(new_map):
    print(f"\n📝 Updating src/dataset.py with new CLASS_MAP...")
    
    # Read current file
    with open('src/dataset.py', 'r') as f:
        content = f.read()
    
    # Find and replace CLASS_MAP
    old_map_start = content.find('CLASS_MAP = {')
    old_map_end = content.find('}', old_map_start) + 1
    
    new_map_str = 'CLASS_MAP = {\n'
    for old_val, new_val in new_map.items():
        new_map_str += f'    {old_val}: {new_val},\n'
    new_map_str += '}'
    
    updated_content = content[:old_map_start] + new_map_str + content[old_map_end:]
    
    # Write updated file
    with open('src/dataset.py', 'w') as f:
        f.write(updated_content)
    
    print("✅ CLASS_MAP updated successfully!")

def test_dataloader():
    print(f"\n🧪 Testing DataLoader...")
    print("-" * 50)
    
    try:
        from torch.utils.data import DataLoader
        from src.dataset import DesertDataset
        from utils.augment import get_train_transforms
        
        # Create dataset
        dataset = DesertDataset('dataset', split='train', transform=get_train_transforms())
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
        
        print(f"Dataset length: {len(dataset)}")
        
        # Test one batch
        images, masks = next(iter(dataloader))
        print(f"Batch shapes:")
        print(f"  Images: {images.shape}")
        print(f"  Masks:  {masks.shape}")
        print(f"  Image dtype: {images.dtype}")
        print(f"  Mask dtype: {masks.dtype}")
        
        # Check mask values
        unique_mask_vals = torch.unique(masks)
        print(f"  Unique mask values: {unique_mask_vals.tolist()}")
        
        print("✅ DataLoader test successful!")
        
    except Exception as e:
        print(f"❌ DataLoader test failed: {e}")

if __name__ == "__main__":
    # Analyze dataset
    new_map = analyze_dataset()
    
    # Update CLASS_MAP
    update_class_map(new_map)
    
    # Test DataLoader
    test_dataloader()
    
    print(f"\n🎉 Dataset analysis complete! Ready for training.")
