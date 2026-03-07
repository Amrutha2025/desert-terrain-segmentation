import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw
import cv2
import torchvision.transforms as transforms
try:
    from torchvision.models import deeplabv3_resnet50
except ImportError:
    # Fallback for older torchvision versions
    from torchvision.models.segmentation import deeplabv3_resnet50
import os
import random

# Simple web interface without Gradio dependencies
http_server = None

# CONSTANTS
MODEL_PATH = 'model/best_model.pth'
NUM_CLASSES = 10
DEVICE = 'cpu'

CLASS_NAMES = [
    'Sky','Sand','Rock','Vegetation','Ground',
    'Logs','Flowers','Water','Clutter','Other'
]

CLASS_COLORS = {
    0:(135,206,235), 1:(194,178,128),
    2:(128,128,128), 3:(34,139,34),
    4:(139,90,43),   5:(101,67,33),
    6:(255,105,180), 7:(0,191,255),
    8:(255,69,0),    9:(200,200,200)
}

MOCK_MODE = False
model = None

def load_model():
    global MOCK_MODE, model
    try:
        model = deeplabv3_resnet50(pretrained=True)
        model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
        model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
        
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model.eval()
            MOCK_MODE = False
            print("Model loaded - LIVE MODE")
        else:
            MOCK_MODE = True
            print("No model found - MOCK MODE")
            model = None
    except Exception as e:
        print(f"No model found - MOCK MODE: {e}")
        MOCK_MODE = True
        model = None
    
    return model

def colorize_mask(mask_array):
    h, w = mask_array.shape
    rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in CLASS_COLORS.items():
        rgb_mask[mask_array == class_id] = color
    
    return Image.fromarray(rgb_mask)

def create_mock_segmentation(image):
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Sky (top 25%)
    mask[:int(h*0.25), :] = 0
    
    # Rock (next 25%)
    mask[int(h*0.25):int(h*0.5), :] = 2
    
    # Sand (bottom 35%)
    mask[int(h*0.65):, :] = 1
    
    # Ground (middle 10%)
    mask[int(h*0.5):int(h*0.65), :] = 4
    
    # Random vegetation patches
    for _ in range(5):
        cx = random.randint(0, w-50)
        cy = random.randint(int(h*0.3), int(h*0.7))
        radius = random.randint(20, 40)
        y, x = np.ogrid[:h, :w]
        mask_circle = (x - cx)**2 + (y - cy)**2 <= radius**2
        mask[mask_circle] = 3
    
    return colorize_mask(mask)

def preprocess_image(pil_image):
    pil_image = pil_image.resize((512, 512), Image.Resampling.LANCZOS)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    tensor = transform(pil_image).unsqueeze(0)
    return tensor

def predict(input_image):
    if input_image is None:
        return None, None
    
    if MOCK_MODE:
        result_img = create_mock_segmentation(input_image)
        class_coverage = {
            'Sky: 25%': 0.25,
            'Sand: 35%': 0.35,
            'Rock: 25%': 0.25,
            'Ground: 10%': 0.10,
            'Vegetation: 5%': 0.05
        }
    else:
        tensor = preprocess_image(input_image)
        
        with torch.no_grad():
            output = model(tensor)
            pred_mask = output['out'].argmax(1).squeeze().numpy()
        
        result_img = colorize_mask(pred_mask)
        
        unique, counts = np.unique(pred_mask, return_counts=True)
        total = pred_mask.size
        class_coverage = {}
        
        for i, c in enumerate(unique):
            if c < len(CLASS_NAMES):
                percentage = counts[i] / total * 100
                class_coverage[f"{CLASS_NAMES[c]}: {percentage:.1f}%"] = percentage
        
        class_coverage = dict(sorted(class_coverage.items(), key=lambda x: x[1], reverse=True)[:5])
    
    side_by_side = create_side_by_side(input_image, result_img)
    
    return side_by_side, class_coverage

def create_side_by_side(original, prediction):
    orig_w, orig_h = original.size
    pred_w, pred_h = prediction.size
    
    new_w = orig_w + pred_w + 20
    new_h = max(orig_h, pred_h)
    
    combined = Image.new('RGB', (new_w, new_h), color='#1a1a1a')
    
    combined.paste(original, (0, 0))
    combined.paste(prediction, (orig_w + 20, 0))
    
    try:
        draw = ImageDraw.Draw(combined)
        draw.text((orig_w//2 - 30, new_h - 30), "Input", fill='white')
        draw.text((orig_w + 20 + pred_w//2 - 50, new_h - 30), "Segmented", fill='white')
    except:
        pass
    
    return combined

def create_legend():
    legend_img = Image.new('RGB', (400, 250), color='#1a1a1a')
    draw = ImageDraw.Draw(legend_img)
    
    y_pos = 20
    for i, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS.values())):
        draw.rectangle([20, y_pos, 50, y_pos + 20], fill=color)
        draw.text((60, y_pos + 2), class_name, fill='white')
        y_pos += 25
    
    return legend_img

def main():
    print("🏜️ Desert Terrain Segmentation")
    print("=" * 50)
    
    # Load model
    load_model()
    
    print(f"Mode: {'🟢 LIVE' if not MOCK_MODE else '🟡 MOCK'}")
    print(f"Classes: {len(CLASS_NAMES)} terrain types")
    print("Architecture: DeepLabV3+ ResNet50")
    print("\nTo test the app:")
    print("1. Place a desert image as 'test_image.jpg' in this folder")
    print("2. Run: python app_simple.py")
    print("3. Check 'result.png' for segmentation output")
    
    # Create legend
    legend_img = create_legend()
    legend_img.save('legend.png')
    print("\nLegend saved as 'legend.png'")
    
    # Test with a sample image if available
    if os.path.exists('test_image.jpg'):
        print("\nProcessing test_image.jpg...")
        test_img = Image.open('test_image.jpg')
        result_img, coverage = predict(test_img)
        
        if result_img:
            result_img.save('result.png')
            print("Result saved as 'result.png'")
            
            print("\nTerrain Coverage:")
            for class_name, percentage in coverage.items():
                print(f"  {class_name}")
        else:
            print("Failed to process image")
    else:
        print("\nNo test_image.jpg found. Create one to test the segmentation.")
    
    # Create a simple test image
    print("\nCreating sample test image...")
    sample_img = Image.new('RGB', (512, 384), color=(135, 206, 235))  # Sky blue
    draw = ImageDraw.Draw(sample_img)
    
    # Add some terrain
    draw.rectangle([0, 200, 512, 384], fill=(194, 178, 128))  # Sand
    draw.ellipse([100, 150, 200, 250], fill=(128, 128, 128))  # Rock
    draw.ellipse([300, 180, 380, 260], fill=(34, 139, 34))  # Vegetation
    
    sample_img.save('test_image.jpg')
    print("Sample test image created as 'test_image.jpg'")
    
    # Process the sample
    print("\nProcessing sample image...")
    result_img, coverage = predict(sample_img)
    
    if result_img:
        result_img.save('result.png')
        print("Result saved as 'result.png'")
        
        print("\nTerrain Coverage:")
        for class_name, percentage in coverage.items():
            print(f"  {class_name}")
    
    print(f"\n✅ App ready! Mode: {'LIVE' if not MOCK_MODE else 'MOCK'}")

if __name__ == "__main__":
    main()
