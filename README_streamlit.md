---
title: Desert Terrain Segmentation
emoji: 🏜️
colorFrom: yellow
colorTo: gray
sdk: streamlit
sdk_version: 1.28.0
app_file: streamlit_app.py
pinned: true
---

# 🏜️ Desert Terrain Segmentation
AI-powered pixel-level scene understanding for autonomous navigation in off-road environments.

## What it does
Upload any desert image → AI segments every pixel into 10 terrain classes instantly

## Classes detected
Sky, Sand, Rock, Vegetation, Ground, Logs, Flowers, Water, Clutter, Other

## Model
- Architecture: DeepLabV3+ ResNet50
- Loss: 70% CrossEntropy + 30% Dice
- Data: Synthetic desert dataset
- Performance: 60.09% mIoU

## How to use
1. Upload a desert image (JPG/PNG)
2. Click "Analyze Terrain"
3. View pixel-level segmentation results
4. See terrain coverage statistics

## Technical Details
- **Framework**: PyTorch + Streamlit
- **Model Size**: ~50MB
- **Inference Time**: <2 seconds
- **Supported Formats**: JPG, JPEG, PNG
- **Max Image Size**: Auto-resized to 512x512

## Try it!
Upload any desert landscape image to see instant AI-powered terrain classification.
