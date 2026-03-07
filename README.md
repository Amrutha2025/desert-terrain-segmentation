---
title: Desert Terrain Segmentation
emoji: 🏜️
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 3.50.0
app_file: app.py
pinned: true
---

# 🏜️ Desert Terrain Segmentation
AI-powered pixel-level scene understanding for 
autonomous navigation in off-road environments.

## What it does
Upload any desert image → AI segments every pixel
into 10 terrain classes instantly

## Classes detected
Sky, Sand, Rock, Vegetation, Ground,
Logs, Flowers, Water, Clutter, Other

## Model
- Architecture: DeepLabV3+ ResNet50
- Loss: 70% CrossEntropy + 30% Dice
- Data: Duality AI Falcon synthetic desert dataset
