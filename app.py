import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
import cv2
import torchvision.transforms as transforms
from torchvision.models import deeplabv3_resnet50
import os
import random

# CONSTANTS
MODEL_PATH = 'model/best_model.pth'
NUM_CLASSES = 10
DEVICE = 'cpu'  # HF free tier uses CPU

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
    # Convert to numpy
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    
    # Create basic mask based on position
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
    # Resize to 512x512
    pil_image = pil_image.resize((512, 512), Image.Resampling.LANCZOS)
    
    # Convert to tensor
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
        # Preprocess
        tensor = preprocess_image(input_image)
        
        # Predict
        with torch.no_grad():
            output = model(tensor)
            pred_mask = output['out'].argmax(1).squeeze().numpy()
        
        # Colorize
        result_img = colorize_mask(pred_mask)
        
        # Calculate class coverage
        unique, counts = np.unique(pred_mask, return_counts=True)
        total = pred_mask.size
        class_coverage = {}
        
        for i, c in enumerate(unique):
            if c < len(CLASS_NAMES):
                percentage = counts[i] / total * 100
                class_coverage[f"{CLASS_NAMES[c]}: {percentage:.1f}%"] = percentage
        
        # Sort by coverage and keep top 5
        class_coverage = dict(sorted(class_coverage.items(), key=lambda x: x[1], reverse=True)[:5])
    
    # Create side by side
    side_by_side = create_side_by_side(input_image, result_img)
    
    return side_by_side, class_coverage

def create_side_by_side(original, prediction):
    # Get dimensions
    orig_w, orig_h = original.size
    pred_w, pred_h = prediction.size
    
    # Create new image with both side by side
    new_w = orig_w + pred_w + 20  # 20px gap
    new_h = max(orig_h, pred_h)
    
    combined = Image.new('RGB', (new_w, new_h), color='#1a1a1a')
    
    # Paste original
    combined.paste(original, (0, 0))
    
    # Paste prediction
    combined.paste(prediction, (orig_w + 20, 0))
    
    # Add labels
    try:
        draw = ImageDraw.Draw(combined)
        font = ImageFont.truetype("arial.ttf", 16)
        
        # Input label
        draw.text((orig_w//2 - 30, new_h - 30), "Input", fill='white', font=font)
        
        # Prediction label  
        draw.text((orig_w + 20 + pred_w//2 - 50, new_h - 30), "Segmented", fill='white', font=font)
    except:
        pass  # Font not available, skip labels
    
    return combined

def create_legend():
    # Create legend image
    legend_img = Image.new('RGB', (400, 250), color='#1a1a1a')
    draw = ImageDraw.Draw(legend_img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except:
        font = None
    
    y_pos = 20
    for i, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS.values())):
        # Color box
        draw.rectangle([20, y_pos, 50, y_pos + 20], fill=color)
        
        # Class name
        if font:
            draw.text((60, y_pos + 2), class_name, fill='white', font=font)
        else:
            draw.text((60, y_pos + 2), class_name, fill='white')
        
        y_pos += 25
    
    return legend_img

# Load model on startup
load_model()

# Create legend
legend_img = create_legend()

# Gradio Interface
title = "🏜️ Desert Terrain Segmentation"
description = """
AI-powered semantic segmentation for autonomous navigation in desert environments.
Upload any desert image to see instant pixel-level terrain classification.

🔬 Model: DeepLabV3+ ResNet50
🎯 Classes: 10 terrain types  
📊 Trained on: Duality AI Falcon synthetic data
"""

with gr.Blocks(theme=gr.themes.Monochrome(), title=title) as demo:
    gr.Markdown(f"# {title}")
    gr.Markdown(description)
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Upload Desert Image")
            
        with gr.Column(scale=1):
            output_image = gr.Image(type="pil", label="Segmentation Result")
    
    with gr.Row():
        class_labels = gr.Label(label="Terrain Coverage", num_top_classes=5)
    
    gr.Markdown("### Class Legend")
    gr.Image(legend_img, label="Terrain Classes")
    
    gr.Markdown("""
    ---
    **Model Status:** {} | **Classes:** {} | **Architecture:** DeepLabV3+ ResNet50
    """.format("🟢 LIVE MODE" if not MOCK_MODE else "🟡 MOCK MODE (No Model)", len(CLASS_NAMES)))
    
    # Set up prediction
    input_image.change(
        fn=predict,
        inputs=input_image,
        outputs=[output_image, class_labels]
    )

if __name__ == "__main__":
    demo.launch(share=False)
