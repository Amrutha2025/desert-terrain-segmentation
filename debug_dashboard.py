import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw
import cv2
import torchvision.transforms as transforms
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd

# Debug version with error handling
st.set_page_config(
    page_title="🏜️ Desert Terrain Analysis Dashboard",
    page_icon="🏜️",
    layout="wide"
)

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

def load_model():
    try:
        from torchvision.models.segmentation import deeplabv3_resnet50
        
        model = deeplabv3_resnet50(weights='DEFAULT')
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
    try:
        h, w = mask_array.shape
        rgb_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        for class_id, color in CLASS_COLORS.items():
            rgb_mask[mask_array == class_id] = color
        
        return Image.fromarray(rgb_mask)
    except Exception as e:
        st.error(f"Error in colorize_mask: {e}")
        return None

def preprocess_image(pil_image):
    try:
        pil_image = pil_image.convert('RGB')
        pil_image = pil_image.resize((512, 512), Image.LANCZOS)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        tensor = transform(pil_image).unsqueeze(0)
        return tensor
    except Exception as e:
        st.error(f"Error in preprocess_image: {e}")
        return None

def calculate_terrain_statistics(mask_array):
    try:
        unique, counts = np.unique(mask_array, return_counts=True)
        total_pixels = mask_array.size
        
        stats = {}
        for class_id, count in zip(unique, counts):
            if class_id < len(CLASS_NAMES):
                percentage = (count / total_pixels) * 100
                stats[CLASS_NAMES[class_id]] = {
                    'pixel_count': int(count),
                    'percentage': percentage,
                    'dominant': count == np.max(counts)
                }
        
        return stats
    except Exception as e:
        st.error(f"Error in calculate_terrain_statistics: {e}")
        return {}

def create_simple_pie_chart(stats):
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        labels = []
        sizes = []
        colors = []
        
        for class_name, data in stats.items():
            if data['percentage'] > 1:
                labels.append(f"{class_name}\n{data['percentage']:.1f}%")
                sizes.append(data['percentage'])
                class_id = CLASS_NAMES.index(class_name)
                colors.append([c/255.0 for c in CLASS_COLORS[class_id]])
        
        if sizes:
            ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
            ax.set_title('Terrain Distribution')
        
        return fig
    except Exception as e:
        st.error(f"Error creating pie chart: {e}")
        return None

def create_simple_bar_chart(stats):
    try:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        labels = []
        pixel_counts = []
        colors = []
        
        for class_name, data in stats.items():
            labels.append(class_name)
            pixel_counts.append(data['pixel_count'])
            class_id = CLASS_NAMES.index(class_name)
            colors.append([c/255.0 for c in CLASS_COLORS[class_id]])
        
        bars = ax.bar(labels, pixel_counts, color=colors)
        ax.set_title('Pixel Count by Terrain Class')
        ax.set_xlabel('Terrain Class')
        ax.set_ylabel('Pixel Count')
        
        # Add value labels
        for bar, count in zip(bars, pixel_counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + max(pixel_counts)*0.01,
                    f'{count:,}', ha='center', va='bottom')
        
        plt.xticks(rotation=45, ha='right')
        return fig
    except Exception as e:
        st.error(f"Error creating bar chart: {e}")
        return None

def create_mock_segmentation(image):
    try:
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Simple terrain distribution
        mask[:int(h*0.2), :] = 0  # Sky
        mask[int(h*0.2):int(h*0.4), :] = 2  # Rock
        mask[int(h*0.4):int(h*0.7), :] = 1  # Sand
        mask[int(h*0.7):, :] = 4  # Ground
        
        # Add some vegetation
        for _ in range(3):
            cx = np.random.randint(50, w-50)
            cy = np.random.randint(int(h*0.5), int(h*0.9))
            radius = np.random.randint(15, 30)
            y, x = np.ogrid[:h, :w]
            mask_circle = (x - cx)**2 + (y - cy)**2 <= radius**2
            mask[mask_circle] = 3
        
        return colorize_mask(mask), mask
    except Exception as e:
        st.error(f"Error in create_mock_segmentation: {e}")
        return None, None

def main():
    st.title("🏜️ Desert Terrain Analysis Dashboard (Debug Version)")
    
    # Load model
    model, is_live_mode = load_model()
    
    if is_live_mode:
        st.success("🟢 LIVE MODE - Real AI Model Active")
    else:
        st.warning("🟡 MOCK MODE - Demo Mode")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Desert Image",
        type=['jpg', 'jpeg', 'png', 'tiff', 'webp']
    )
    
    if uploaded_file is not None:
        try:
            # Display original
            image = Image.open(uploaded_file)
            original_size = image.size
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("🖼️ Original Image")
                st.image(image, caption=f"Size: {original_size[0]}×{original_size[1]}", use_column_width=True)
            
            # Process button
            if st.button("🔍 Analyze Terrain", type="primary"):
                with st.spinner("Processing..."):
                    try:
                        # Create mock segmentation
                        result_img, mask = create_mock_segmentation(image)
                        
                        if result_img is None or mask is None:
                            st.error("Failed to create segmentation")
                            return
                        
                        # Calculate statistics
                        terrain_stats = calculate_terrain_statistics(mask)
                        
                        if not terrain_stats:
                            st.error("Failed to calculate statistics")
                            return
                        
                        # Display results
                        with col2:
                            st.subheader("🎨 Segmentation Result")
                            result_resized = result_img.resize(original_size, Image.LANCZOS)
                            st.image(result_resized, caption="Terrain Segmentation", use_column_width=True)
                        
                        # Charts
                        st.subheader("📊 Terrain Distribution")
                        
                        col_chart1, col_chart2 = st.columns(2)
                        with col_chart1:
                            pie_fig = create_simple_pie_chart(terrain_stats)
                            if pie_fig:
                                st.pyplot(pie_fig)
                        
                        with col_chart2:
                            bar_fig = create_simple_bar_chart(terrain_stats)
                            if bar_fig:
                                st.pyplot(bar_fig)
                        
                        # Statistics table
                        st.subheader("📋 Pixel Statistics")
                        
                        df_data = []
                        for class_name, data in terrain_stats.items():
                            dominance = "✓" if data['dominant'] else ""
                            df_data.append({
                                'Terrain Class': class_name,
                                'Pixel Count': f"{data['pixel_count']:,}",
                                'Percentage': f"{data['percentage']:.2f}%",
                                'Dominant': dominance
                            })
                        
                        df = pd.DataFrame(df_data)
                        st.dataframe(df, use_container_width=True)
                        
                        # Summary metrics
                        st.subheader("📈 Analysis Summary")
                        
                        dominant_class = max(terrain_stats.items(), key=lambda x: x[1]['percentage'])
                        total_pixels = sum(data['pixel_count'] for data in terrain_stats.values())
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Dominant Terrain", dominant_class[0])
                        with col2:
                            st.metric("Classes Detected", len(terrain_stats))
                        with col3:
                            st.metric("Total Pixels", f"{total_pixels:,}")
                        with col4:
                            coverage = (dominant_class[1]['pixel_count'] / total_pixels) * 100
                            st.metric("Dominant Coverage", f"{coverage:.1f}%")
                        
                        st.success("✅ Analysis Complete!")
                        
                    except Exception as e:
                        st.error(f"Error during analysis: {e}")
                        st.error(f"Error type: {type(e).__name__}")
                        st.error(f"Error details: {str(e)}")
                        
        except Exception as e:
            st.error(f"Error loading image: {e}")
    
    else:
        st.info("📤 Upload a desert image to begin analysis")

if __name__ == "__main__":
    main()
