# Test fixed sky detection with priority
def test_fixed_sky_detection():
    # Sky blue RGB values (135, 206, 235)
    r, g, b = 135, 206, 235
    
    print(f"Testing FIXED sky detection for RGB: ({r}, {g}, {b})")
    
    # Test sky detection (FIRST priority)
    sky_condition1 = (b >= 130 and g >= 110 and r >= 90)
    sky_condition2 = False  # HSV condition
    sky_condition3 = False  # Hue condition
    is_sky = sky_condition1 or sky_condition2 or sky_condition3
    
    print(f"Sky detection (FIRST): {is_sky}")
    
    # Test water detection (AFTER sky)
    water_condition = (b >= r + 15 and b >= g + 15 and b >= 60 and not (b >= 200 and g >= 180 and r >= 150))
    print(f"Water detection (AFTER sky): {water_condition}")
    
    if is_sky:
        print("✅ SUCCESS: Sky blue detected as SKY (water check skipped)")
    elif water_condition:
        print("❌ PROBLEM: Sky blue detected as WATER")
    else:
        print("❌ PROBLEM: Sky blue not detected")

test_fixed_sky_detection()
