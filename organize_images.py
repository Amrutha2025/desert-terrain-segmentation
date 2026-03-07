import os
import shutil

# Keep only these 4 images for the website
keep_images = [
    'sahara_dunes_1.jpg',    # Sand terrain
    'rocky_desert_1.jpg',    # Rock terrain  
    'desert_vegetation_1.jpg', # Vegetation terrain
    'aerial_desert_1.jpg'    # Aerial/Mixed terrain
]

# Create remaining_images folder if not exists
os.makedirs('remaining_images', exist_ok=True)

# Move images from diverse_images to remaining_images
diverse_folder = 'diverse_images'
remaining_folder = 'remaining_images'

if os.path.exists(diverse_folder):
    all_files = os.listdir(diverse_folder)
    
    moved_count = 0
    kept_count = 0
    
    for file in all_files:
        if file.endswith(('.jpg', '.jpeg', '.png')):
            if file in keep_images:
                print(f"✅ Keeping: {file}")
                kept_count += 1
            else:
                # Move to remaining_images
                src_path = os.path.join(diverse_folder, file)
                dst_path = os.path.join(remaining_folder, file)
                
                try:
                    shutil.move(src_path, dst_path)
                    print(f"📦 Moved: {file}")
                    moved_count += 1
                except Exception as e:
                    print(f"❌ Error moving {file}: {e}")
    
    print(f"\n📊 Summary:")
    print(f"✅ Kept in diverse_images: {kept_count} images")
    print(f"📦 Moved to remaining_images: {moved_count} images")
    print(f"📁 Total images: {kept_count + moved_count}")
    
    # Show remaining images
    print(f"\n🌍 Images for Website:")
    for img in keep_images:
        if os.path.exists(os.path.join(diverse_folder, img)):
            print(f"  - {img}")
else:
    print("❌ diverse_images folder not found")
