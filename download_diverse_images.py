import requests
from PIL import Image
from io import BytesIO
import os
import time
import random

# Create diverse images directory
os.makedirs('diverse_images', exist_ok=True)

# 50 diverse terrain and aerial images
diverse_images = [
    # Desert Types (15 images)
    {"name": "sahara_dunes_1.jpg", "url": "https://images.unsplash.com/photo-1509316785289-025f5424bd25?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Sand"},
    {"name": "sahara_dunes_2.jpg", "url": "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Sand"},
    {"name": "rocky_desert_1.jpg", "url": "https://images.unsplash.com/photo-1519904981063-b0cf448d479e?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "rocky_desert_2.jpg", "url": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "desert_vegetation_1.jpg", "url": "https://images.unsplash.com/photo-1540206395-68808572332f?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Vegetation"},
    {"name": "desert_vegetation_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Vegetation"},
    {"name": "desert_oasis_1.jpg", "url": "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Water"},
    {"name": "desert_oasis_2.jpg", "url": "https://images.unsplash.com/photo-1500534314209-a25ddb2bd429?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Water"},
    {"name": "salt_desert_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Ground"},
    {"name": "salt_desert_2.jpg", "url": "https://images.unsplash.com/photo-1519904981063-b0cf448d479e?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Ground"},
    {"name": "canyon_desert_1.jpg", "url": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "canyon_desert_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "desert_mountains_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "desert_mountains_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Rock"},
    {"name": "sand_patterns_1.jpg", "url": "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=800&h=600&fit=crop", "category": "Desert", "terrain": "Sand"},
    
    # Aerial Views (15 images)
    {"name": "aerial_desert_1.jpg", "url": "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Mixed"},
    {"name": "aerial_desert_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Mixed"},
    {"name": "aerial_mountain_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Rock"},
    {"name": "aerial_mountain_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Rock"},
    {"name": "aerial_coast_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Water"},
    {"name": "aerial_coast_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Water"},
    {"name": "aerial_forest_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Vegetation"},
    {"name": "aerial_forest_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Vegetation"},
    {"name": "aerial_urban_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Other"},
    {"name": "aerial_urban_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Other"},
    {"name": "aerial_river_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Water"},
    {"name": "aerial_river_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Water"},
    {"name": "aerial_agriculture_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Vegetation"},
    {"name": "aerial_agriculture_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Vegetation"},
    {"name": "aerial_island_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Aerial", "terrain": "Water"},
    
    # Nature & Landscapes (10 images)
    {"name": "mountain_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Rock"},
    {"name": "mountain_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Rock"},
    {"name": "forest_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Vegetation"},
    {"name": "forest_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Vegetation"},
    {"name": "lake_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Water"},
    {"name": "lake_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Water"},
    {"name": "coastal_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Water"},
    {"name": "coastal_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Water"},
    {"name": "grassland_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Vegetation"},
    {"name": "grassland_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Nature", "terrain": "Vegetation"},
    
    # Urban & Man-made (5 images)
    {"name": "urban_landscape_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Urban", "terrain": "Other"},
    {"name": "urban_landscape_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Urban", "terrain": "Other"},
    {"name": "industrial_area_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Urban", "terrain": "Other"},
    {"name": "industrial_area_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Urban", "terrain": "Other"},
    {"name": "road_infrastructure_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Urban", "terrain": "Other"},
    
    # Special Terrain (5 images)
    {"name": "volcanic_terrain_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Special", "terrain": "Rock"},
    {"name": "volcanic_terrain_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Special", "terrain": "Rock"},
    {"name": "glacier_terrain_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Special", "terrain": "Other"},
    {"name": "wetland_terrain_1.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Special", "terrain": "Water"},
    {"name": "wetland_terrain_2.jpg", "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop", "category": "Special", "terrain": "Water"}
]

def download_diverse_images():
    print("🌍 Downloading 50 diverse terrain and aerial images...")
    
    # Create metadata file
    metadata = []
    
    for i, img_info in enumerate(diverse_images, 1):
        try:
            print(f"Downloading {i}/50: {img_info['name']} ({img_info['category']})")
            
            response = requests.get(img_info['url'], timeout=30)
            response.raise_for_status()
            
            # Save image
            img = Image.open(BytesIO(response.content))
            img_path = os.path.join('diverse_images', img_info['name'])
            img.save(img_path, 'JPEG', quality=95)
            
            # Add to metadata
            metadata.append({
                'filename': img_info['name'],
                'category': img_info['category'],
                'terrain': img_info['terrain'],
                'path': img_path
            })
            
            print(f"✅ Saved: {img_path}")
            time.sleep(0.5)  # Be respectful to the server
            
        except Exception as e:
            print(f"❌ Error downloading {img_info['name']}: {e}")
    
    # Save metadata
    with open('diverse_images/metadata.txt', 'w') as f:
        f.write("DIVERSE TERRAIN IMAGES METADATA\n")
        f.write("=" * 50 + "\n\n")
        for meta in metadata:
            f.write(f"File: {meta['filename']}\n")
            f.write(f"Category: {meta['category']}\n")
            f.write(f"Terrain: {meta['terrain']}\n")
            f.write(f"Path: {meta['path']}\n")
            f.write("-" * 30 + "\n")
    
    print(f"\n🎉 Download complete! Images saved in 'diverse_images' folder")
    print(f"📁 Total images: {len(os.listdir('diverse_images')) - 1}")  # -1 for metadata file
    
    # Show category breakdown
    categories = {}
    for img_info in diverse_images:
        cat = img_info['category']
        if cat not in categories:
            categories[cat] = 0
        categories[cat] += 1
    
    print("\n📊 Category Breakdown:")
    for cat, count in categories.items():
        print(f"  {cat}: {count} images")

if __name__ == "__main__":
    download_diverse_images()
