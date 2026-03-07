from PIL import Image
import numpy as np

def analyze_image_content(image):
    """Analyze actual image content to determine terrain distribution"""
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Convert to HSV for better color analysis
    img_hsv = np.array(image.convert('HSV'))
    
    # Analyze each pixel and assign terrain class based on color
    for y in range(h):
        for x in range(w):
            r, g, b = img_array[y, x]
            h_val, s_val, v_val = img_hsv[y, x]
            
            # Sky detection (light blue/white/gray)
            if ((b > 150 and g > 120 and r > 100) or  # Light colors
                (v_val > 180 and s_val < 80) or      # Low saturation, high value
                (h_val in range(180, 240) and v_val > 150)):  # Blue hues
                mask[y, x] = 0  # Sky
            
            # Sand detection (yellowish/brownish)
            elif (r > 140 and g > 100 and b < 120) or (h_val in range(20, 60) and s_val > 30 and v_val > 80):
                mask[y, x] = 1  # Sand
            
            # Rock detection (gray/dark colors)
            elif (abs(r - g) < 40 and abs(g - b) < 40 and r < 140 and g < 140 and b < 140):
                mask[y, x] = 2  # Rock
            
            # Vegetation detection (green)
            elif g > r + 15 and g > b + 15 and g > 70:
                mask[y, x] = 3  # Vegetation
            
            # Water detection (blue)
            elif b > r + 20 and b > g + 20 and b > 70:
                mask[y, x] = 7  # Water
            
            # Ground detection (brown/dark)
            else:
                mask[y, x] = 4  # Ground
    
    return mask

# Test with sky-blue image (like your uploaded image)
print("🧪 Testing Terrain Analysis")
print("=" * 40)

# Create sky-blue image
sky_image = Image.new('RGB', (50, 50), (135, 206, 235))  # Sky blue
mask = analyze_image_content(sky_image)

# Count terrain types
unique, counts = np.unique(mask, return_counts=True)
terrain_counts = dict(zip(unique, counts))

terrain_names = {0: 'Sky', 1: 'Sand', 2: 'Rock', 3: 'Vegetation', 4: 'Ground', 7: 'Water'}

print("📊 Results for sky-blue image:")
for terrain_id, count in terrain_counts.items():
    terrain_name = terrain_names.get(terrain_id, f'Unknown({terrain_id})')
    percentage = (count / mask.size) * 100
    print(f"  {terrain_name}: {percentage:.1f}%")

# Find dominant
dominant = max(terrain_counts.items(), key=lambda x: x[1])
dominant_name = terrain_names.get(dominant[0], f'Unknown({dominant[0]})')
print(f"\n🏆 Dominant terrain: {dominant_name}")

# Test with sand image
print("\n" + "=" * 40)
sand_image = Image.new('RGB', (50, 50), (194, 178, 128))  # Sand color
mask = analyze_image_content(sand_image)

unique, counts = np.unique(mask, return_counts=True)
terrain_counts = dict(zip(unique, counts))

print("📊 Results for sand image:")
for terrain_id, count in terrain_counts.items():
    terrain_name = terrain_names.get(terrain_id, f'Unknown({terrain_id})')
    percentage = (count / mask.size) * 100
    print(f"  {terrain_name}: {percentage:.1f}%")

dominant = max(terrain_counts.items(), key=lambda x: x[1])
dominant_name = terrain_names.get(dominant[0], f'Unknown({dominant[0]})')
print(f"\n🏆 Dominant terrain: {dominant_name}")

print("\n✅ Test completed! Your sky image should now show 'Sky' as dominant terrain.")
