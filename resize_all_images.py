import os
from PIL import Image

def resize_images_in_folder(folder_path, target_size=(400, 300), quality=85):
    """Resize all images in a folder to target size"""
    print(f"🔍 Resizing images in {folder_path} to {target_size}...")
    
    if not os.path.exists(folder_path):
        print(f"❌ Folder {folder_path} not found")
        return
    
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print(f"❌ No images found in {folder_path}")
        return
    
    resized_count = 0
    total_size_before = 0
    total_size_after = 0
    
    for filename in image_files:
        filepath = os.path.join(folder_path, filename)
        
        try:
            # Get original size
            original_size = os.path.getsize(filepath)
            total_size_before += original_size
            
            # Open and resize image
            with Image.open(filepath) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize image
                resized_img = img.resize(target_size, Image.LANCZOS)
                
                # Save resized image
                resized_img.save(filepath, 'JPEG', quality=quality, optimize=True)
                
                # Get new size
                new_size = os.path.getsize(filepath)
                total_size_after += new_size
                
                size_reduction = (original_size - new_size) / original_size * 100
                print(f"✅ {filename}: {original_size//1024}KB → {new_size//1024}KB (-{size_reduction:.1f}%)")
                resized_count += 1
                
        except Exception as e:
            print(f"❌ Error resizing {filename}: {e}")
    
    total_reduction = (total_size_before - total_size_after) / total_size_before * 100
    print(f"\n📊 Summary for {folder_path}:")
    print(f"📁 Images resized: {resized_count}")
    print(f"💾 Size before: {total_size_before//1024}KB")
    print(f"💾 Size after: {total_size_after//1024}KB")
    print(f"📉 Total reduction: {total_reduction:.1f}%")
    print(f"📈 Space saved: {(total_size_before - total_size_after)//1024}KB")

def resize_all_terrain_images():
    """Resize images in both diverse_images and remaining_images folders"""
    print("🖼️ RESIZING ALL TERRAIN IMAGES")
    print("=" * 50)
    
    # Resize website images (smaller for faster loading)
    print("\n🌐 Website Images (diverse_images/):")
    resize_images_in_folder('diverse_images', target_size=(300, 225), quality=80)
    
    # Resize remaining images (medium size for analysis)
    print("\n📚 Remaining Images (remaining_images/):")
    resize_images_in_folder('remaining_images', target_size=(400, 300), quality=85)
    
    print("\n🎉 All images resized successfully!")
    print("✅ Website images: 300x225 (faster loading)")
    print("✅ Remaining images: 400x300 (good quality for analysis)")

if __name__ == "__main__":
    resize_all_terrain_images()
