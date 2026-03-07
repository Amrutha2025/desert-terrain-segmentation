import os
import numpy as np
from PIL import Image, ImageDraw
import random
import cv2

# Create synthetic desert dataset
def create_desert_scene(width=512, height=512):
    # Create base canvas
    img = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(img)
    
    # Sky gradient (top 40%)
    for y in range(int(height * 0.4)):
        color_value = int(135 + (206 - 135) * (y / (height * 0.4)))
        color = (color_value, color_value + 71, 235)  # Sky blue gradient
        draw.line([(0, y), (width, y)], fill=color)
    
    # Sand (bottom 30%)
    draw.rectangle([0, int(height * 0.7), width, height], fill=(194, 178, 128))
    
    # Ground/middle area (30%)
    draw.rectangle([0, int(height * 0.4), width, int(height * 0.7)], fill=(139, 90, 43))
    
    # Add rocks
    for _ in range(random.randint(3, 8)):
        x = random.randint(50, width - 50)
        y = random.randint(int(height * 0.3), int(height * 0.8))
        size = random.randint(20, 60)
        draw.ellipse([x-size, y-size, x+size, y+size], fill=(128, 128, 128))
    
    # Add vegetation patches
    for _ in range(random.randint(2, 5)):
        x = random.randint(30, width - 30)
        y = random.randint(int(height * 0.5), int(height * 0.9))
        size = random.randint(15, 40)
        draw.ellipse([x-size, y-size, x+size, y+size], fill=(34, 139, 34))
    
    # Add water (small pond)
    if random.random() > 0.7:
        x = random.randint(100, width - 100)
        y = random.randint(int(height * 0.6), height - 50)
        w = random.randint(40, 80)
        h = random.randint(30, 50)
        draw.ellipse([x-w, y-h, x+w, y+h], fill=(0, 191, 255))
    
    # Add logs
    for _ in range(random.randint(0, 3)):
        x1 = random.randint(50, width - 100)
        y1 = random.randint(int(height * 0.6), height - 50)
        x2 = x1 + random.randint(30, 80)
        y2 = y1 + random.randint(-10, 10)
        draw.rectangle([x1, y1-5, x2, y1+5], fill=(101, 67, 33))
    
    # Add flowers (small colorful spots)
    for _ in range(random.randint(5, 15)):
        x = random.randint(20, width - 20)
        y = random.randint(int(height * 0.5), height - 20)
        draw.ellipse([x-3, y-3, x+3, y+3], fill=(255, 105, 180))
    
    return img

def create_mask_from_image(img):
    width, height = img.size
    mask = Image.new('L', (width, height), 0)  # Default to Other class
    draw = ImageDraw.Draw(mask)
    
    # Simple color-based segmentation for synthetic data
    pixels = np.array(img)
    
    # Create mask based on color ranges
    mask_array = np.zeros((height, width), dtype=np.uint8)
    
    for y in range(height):
        for x in range(width):
            r, g, b = pixels[y, x]
            
            # Sky detection (light blue)
            if b > 200 and r > 100 and g > 150:
                mask_array[y, x] = 0  # Sky
            # Sand detection (tan)
            elif r > 180 and g > 160 and b > 100:
                mask_array[y, x] = 1  # Sand
            # Rock detection (gray)
            elif abs(r - g) < 30 and abs(g - b) < 30 and r < 150:
                mask_array[y, x] = 2  # Rock
            # Vegetation detection (green)
            elif g > r + 30 and g > b + 30:
                mask_array[y, x] = 3  # Vegetation
            # Ground detection (brown)
            elif r > 100 and g > 50 and b < 100:
                mask_array[y, x] = 4  # Ground
            # Water detection (cyan)
            elif b > g + 50 and b > r + 50:
                mask_array[y, x] = 7  # Water
            # Log detection (dark brown)
            elif r < 120 and g < 80 and b < 50:
                mask_array[y, x] = 5  # Logs
            # Flower detection (pink)
            elif r > 200 and g < 150 and b > 150:
                mask_array[y, x] = 6  # Flowers
            else:
                mask_array[y, x] = 9  # Other
    
    return Image.fromarray(mask_array)

def create_dataset():
    print("🏜️ Creating Synthetic Desert Dataset...")
    
    # Dataset structure
    splits = ['train', 'val', 'test']
    num_images = {'train': 100, 'val': 30, 'test': 20}
    
    for split in splits:
        print(f"\nCreating {split} split...")
        
        # Create directories
        os.makedirs(f'dataset/{split}/images', exist_ok=True)
        os.makedirs(f'dataset/{split}/masks', exist_ok=True)
        
        for i in range(num_images[split]):
            # Create image
            img = create_desert_scene()
            
            # Create mask
            mask = create_mask_from_image(img)
            
            # Save files
            img_filename = f'{split}_{i:03d}.jpg'
            mask_filename = f'{split}_{i:03d}.png'
            
            img.save(f'dataset/{split}/images/{img_filename}')
            mask.save(f'dataset/{split}/masks/{mask_filename}')
            
            if (i + 1) % 10 == 0:
                print(f"  Created {i + 1}/{num_images[split]} images")
    
    print(f"\n✅ Dataset created successfully!")
    print(f"📊 Total images: {sum(num_images.values())}")
    print(f"📁 Location: dataset/")
    
    # Print dataset statistics
    print("\n📈 Dataset Statistics:")
    for split in splits:
        img_count = len(os.listdir(f'dataset/{split}/images'))
        mask_count = len(os.listdir(f'dataset/{split}/masks'))
        print(f"  {split}: {img_count} images, {mask_count} masks")

if __name__ == "__main__":
    create_dataset()
