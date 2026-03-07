import os
import hashlib
from PIL import Image

def get_file_hash(filepath):
    """Calculate MD5 hash of a file"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def find_and_remove_duplicates(folder_path):
    """Find and remove duplicate images"""
    print(f"🔍 Scanning {folder_path} for duplicates...")
    
    # Get all image files
    image_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            image_files.append(file)
    
    print(f"📁 Found {len(image_files)} image files")
    
    # Calculate hashes
    file_hashes = {}
    duplicates = []
    
    for file in image_files:
        filepath = os.path.join(folder_path, file)
        try:
            file_hash = get_file_hash(filepath)
            
            if file_hash in file_hashes:
                # Found duplicate
                original = file_hashes[file_hash]
                duplicates.append((file, original))
                print(f"🔄 Duplicate found: {file} (same as {original})")
            else:
                file_hashes[file_hash] = file
                
        except Exception as e:
            print(f"❌ Error processing {file}: {e}")
    
    # Remove duplicates
    removed_count = 0
    for duplicate, original in duplicates:
        duplicate_path = os.path.join(folder_path, duplicate)
        try:
            os.remove(duplicate_path)
            print(f"🗑️ Removed: {duplicate} (duplicate of {original})")
            removed_count += 1
        except Exception as e:
            print(f"❌ Error removing {duplicate}: {e}")
    
    print(f"\n✅ Summary:")
    print(f"📁 Original files: {len(file_hashes)}")
    print(f"🔄 Duplicates found: {len(duplicates)}")
    print(f"🗑️ Files removed: {removed_count}")
    print(f"📊 Remaining files: {len(file_hashes)}")
    
    return len(file_hashes)

if __name__ == "__main__":
    folder = "remaining_images"
    if os.path.exists(folder):
        remaining_count = find_and_remove_duplicates(folder)
        print(f"\n🎉 Cleaned up! {remaining_count} unique images remain in {folder}/")
    else:
        print(f"❌ Folder {folder} not found")
