import requests
from PIL import Image
from io import BytesIO
import os
import time

# Create images directory
os.makedirs('sample_images', exist_ok=True)

# Real desert images for analysis
desert_images = [
    {
        "name": "sahara_dunes.jpg",
        "url": "https://images.unsplash.com/photo-1509316785289-025f5424bd25?w=800&h=600&fit=crop",
        "description": "Classic Sahara sand dunes"
    },
    {
        "name": "rocky_desert.jpg",
        "url": "https://images.unsplash.com/photo-1519904981063-b0cf448d479e?w=800&h=600&fit=crop",
        "description": "Rocky desert formations"
    },
    {
        "name": "desert_vegetation.jpg",
        "url": "https://images.unsplash.com/photo-1540206395-68808572332f?w=800&h=600&fit=crop",
        "description": "Desert with sparse vegetation"
    },
    {
        "name": "aerial_desert.jpg",
        "url": "https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=800&h=600&fit=crop",
        "description": "Aerial desert view"
    },
    {
        "name": "desert_oasis.jpg",
        "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop",
        "description": "Desert oasis with water"
    },
    {
        "name": "canyon_desert.jpg",
        "url": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=800&h=600&fit=crop",
        "description": "Desert canyon landscape"
    },
    {
        "name": "sand_dunes.jpg",
        "url": "https://images.unsplash.com/photo-1469474968028-56623f02e42e?w=800&h=600&fit=crop",
        "description": "Wind-blown sand dunes"
    },
    {
        "name": "desert_mountains.jpg",
        "url": "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=800&h=600&fit=crop",
        "description": "Desert mountains and valleys"
    }
]

def download_images():
    print("🏜️ Downloading real desert images for analysis...")
    
    for i, img_info in enumerate(desert_images, 1):
        try:
            print(f"Downloading {i}/{len(desert_images)}: {img_info['name']}")
            
            response = requests.get(img_info['url'], timeout=30)
            response.raise_for_status()
            
            # Save image
            img = Image.open(BytesIO(response.content))
            img_path = os.path.join('sample_images', img_info['name'])
            img.save(img_path, 'JPEG', quality=95)
            
            print(f"✅ Saved: {img_path}")
            time.sleep(1)  # Be respectful to the server
            
        except Exception as e:
            print(f"❌ Error downloading {img_info['name']}: {e}")
    
    print(f"\n🎉 Download complete! Images saved in 'sample_images' folder")
    print(f"📁 Total images: {len(os.listdir('sample_images'))}")

if __name__ == "__main__":
    download_images()
