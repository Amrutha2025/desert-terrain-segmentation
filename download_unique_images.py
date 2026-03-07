import requests
from PIL import Image
from io import BytesIO
import os
import time

# Unique images to download (no duplicates)
unique_images = [
    {"name": "sahara_sand_dunes.jpg", "url": "https://picsum.photos/seed/sahara-dunes-unique/800/600.jpg", "description": "Sahara sand dunes"},
    {"name": "rocky_formation.jpg", "url": "https://picsum.photos/seed/rocky-formation-unique/800/600.jpg", "description": "Rocky desert formation"},
    {"name": "desert_plants.jpg", "url": "https://picsum.photos/seed/desert-plants-unique/800/600.jpg", "description": "Desert vegetation"},
    {"name": "mountain_peak.jpg", "url": "https://picsum.photos/seed/mountain-peak-unique/800/600.jpg", "description": "Mountain peak terrain"},
    {"name": "forest_dense.jpg", "url": "https://picsum.photos/seed/forest-dense-unique/800/600.jpg", "description": "Dense forest"},
    {"name": "calm_lake.jpg", "url": "https://picsum.photos/seed/calm-lake-unique/800/600.jpg", "description": "Calm lake landscape"},
    {"name": "coastal_beach.jpg", "url": "https://picsum.photos/seed/coastal-beach-unique/800/600.jpg", "description": "Coastal beach"},
    {"name": "grassland_field.jpg", "url": "https://picsum.photos/seed/grassland-field-unique/800/600.jpg", "description": "Grassland field"},
    {"name": "city_skyline.jpg", "url": "https://picsum.photos/seed/city-skyline-unique/800/600.jpg", "description": "City skyline"},
    {"name": "factory_industrial.jpg", "url": "https://picsum.photos/seed/factory-industrial-unique/800/600.jpg", "description": "Industrial factory"},
    {"name": "highway_road.jpg", "url": "https://picsum.photos/seed/highway-road-unique/800/600.jpg", "description": "Highway infrastructure"},
    {"name": "volcano_crater.jpg", "url": "https://picsum.photos/seed/volcano-crater-unique/800/600.jpg", "description": "Volcano crater"},
    {"name": "glacier_ice.jpg", "url": "https://picsum.photos/seed/glacier-ice-unique/800/600.jpg", "description": "Glacier ice terrain"},
    {"name": "wetland_marsh.jpg", "url": "https://picsum.photos/seed/wetland-marsh-unique/800/600.jpg", "description": "Wetland marsh"},
    {"name": "river_water.jpg", "url": "https://picsum.photos/seed/river-water-unique/800/600.jpg", "description": "River water flow"}
]

def download_unique_images():
    print("🌍 Downloading 15 unique terrain images...")
    
    folder = 'remaining_images'
    downloaded = 0
    
    for i, img_info in enumerate(unique_images, 1):
        try:
            print(f"Downloading {i}/15: {img_info['name']}")
            
            response = requests.get(img_info['url'], timeout=30)
            response.raise_for_status()
            
            # Save image
            img = Image.open(BytesIO(response.content))
            img_path = os.path.join(folder, img_info['name'])
            img.save(img_path, 'JPEG', quality=95)
            
            print(f"✅ Saved: {img_path}")
            downloaded += 1
            time.sleep(0.5)  # Be respectful
            
        except Exception as e:
            print(f"❌ Error downloading {img_info['name']}: {e}")
    
    print(f"\n🎉 Download complete! {downloaded} new unique images added")
    
    # Count total images
    total_images = len([f for f in os.listdir(folder) if f.endswith('.jpg')])
    print(f"📁 Total images in {folder}: {total_images}")

if __name__ == "__main__":
    download_unique_images()
