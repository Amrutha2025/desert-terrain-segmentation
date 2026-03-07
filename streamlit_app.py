import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw
import cv2
import torchvision.transforms as transforms
import sys
import os

# Add project paths
sys.path.append('.')
sys.path.append('./src')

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

# Page config
st.set_page_config(
    page_title="🏜️ Desert Terrain Segmentation",
    page_icon="🏜️",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    try:
        from torchvision.models.segmentation import deeplabv3_resnet50
        
        model = deeplabv3_resnet50(pretrained=True)
        model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
        model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
        
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model.eval()
            return model, True
        else:
            return None, False
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, False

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
        cx = np.random.randint(0, w-50)
        cy = np.random.randint(int(h*0.3), int(h*0.7))
        radius = np.random.randint(20, 40)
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

def predict(input_image, model, is_live_mode):
    if is_live_mode and model is not None:
        # Real model prediction
        tensor = preprocess_image(input_image)
        
        with torch.no_grad():
            output = model(tensor)
            pred_mask = output['out'].argmax(1).squeeze().numpy()
        
        result_img = colorize_mask(pred_mask)
        
        # Calculate class coverage
        unique, counts = np.unique(pred_mask, return_counts=True)
        total = pred_mask.size
        class_coverage = {}
        
        for i, c in enumerate(unique):
            if c < len(CLASS_NAMES):
                percentage = counts[i] / total * 100
                class_coverage[CLASS_NAMES[c]] = percentage
        
        return result_img, class_coverage
    else:
        # Mock prediction
        result_img = create_mock_segmentation(input_image)
        class_coverage = {
            'Sky': 25.0,
            'Sand': 35.0,
            'Rock': 25.0,
            'Ground': 10.0,
            'Vegetation': 5.0
        }
        return result_img, class_coverage

def create_legend():
    legend_img = Image.new('RGB', (400, 300), color='#f0f0f0')
    draw = ImageDraw.Draw(legend_img)
    
    y_pos = 20
    for i, (class_name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS.values())):
        # Color box
        draw.rectangle([20, y_pos, 50, y_pos + 20], fill=color)
        # Class name
        draw.text((60, y_pos + 2), class_name, fill='black')
        y_pos += 25
    
    return legend_img

# Main app
def main():
    # Header
    st.title("🏜️ Desert Terrain Segmentation")
    st.markdown("""
    AI-powered semantic segmentation for autonomous navigation in desert environments.
    Upload any desert image to see instant pixel-level terrain classification.
    """)
    
    # Load model
    model, is_live_mode = load_model()
    
    # Model status
    if is_live_mode:
        st.success("🟢 LIVE MODE - Real AI Model Active")
    else:
        st.warning("🟡 MOCK MODE - Demo Mode (No trained model found)")
    
    # Sidebar info
    with st.sidebar:
        st.header("📊 Model Info")
        st.write(f"**Architecture:** DeepLabV3+ ResNet50")
        st.write(f"**Classes:** {len(CLASS_NAMES)} terrain types")
        st.write(f"**Device:** {DEVICE}")
        
        st.header("🎨 Classes Detected")
        for i, class_name in enumerate(CLASS_NAMES):
            color = CLASS_COLORS[i]
            st.markdown(f"🟦 **{class_name}**")
        
        st.header("📖 Instructions")
        st.write("1. Upload a desert image")
        st.write("2. Click 'Analyze Terrain'")
        st.write("3. View segmentation results")
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a desert image...",
            type=['jpg', 'jpeg', 'png']
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("🔍 Analyze Terrain", type="primary"):
                with st.spinner("Analyzing terrain..."):
                    result_img, class_coverage = predict(image, model, is_live_mode)
                
                # Display results
                st.success("Analysis Complete!")
                
                # Show side by side
                st.header("📊 Segmentation Result")
                
                # Create side by side comparison
                orig_w, orig_h = image.size
                result_img_resized = result_img.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
                
                # Create combined image
                combined_width = orig_w * 2 + 20
                combined_height = orig_h
                combined_img = Image.new('RGB', (combined_width, combined_height), color='white')
                
                combined_img.paste(image, (0, 0))
                combined_img.paste(result_img_resized, (orig_w + 20, 0))
                
                st.image(combined_img, caption="Original | Segmented", use_column_width=True)
                
                # Show class coverage
                st.header("📈 Terrain Coverage")
                
                # Sort by coverage
                sorted_coverage = sorted(class_coverage.items(), key=lambda x: x[1], reverse=True)
                
                for class_name, percentage in sorted_coverage:
                    st.write(f"**{class_name}:** {percentage:.1f}%")
        
        else:
            st.info("Please upload an image to get started.")
    
    with col2:
        st.header("🎨 Class Legend")
        legend_img = create_legend()
        st.image(legend_img, caption="Terrain Classification Colors")
        
        st.header("ℹ️ About")
        st.markdown("""
        **Model:** DeepLabV3+ with ResNet50 backbone
        
        **Training:** Synthetic desert dataset with 6 terrain classes
        
        **Use Cases:**
        - 🚗 Autonomous vehicle navigation
        - 🚁 Drone terrain mapping
        - 🥾 Hiking trail analysis
        - 🔬 Environmental monitoring
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("🏆 Built for 24-hour hackathon | Powered by PyTorch & Streamlit")

if __name__ == "__main__":
    main()
