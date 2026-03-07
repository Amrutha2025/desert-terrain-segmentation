# Test sky detection with exact sky blue values
def test_sky_detection():
    # Sky blue RGB values (135, 206, 235)
    r, g, b = 135, 206, 235
    
    print(f"Testing sky blue RGB: ({r}, {g}, {b})")
    
    # Test the improved sky detection conditions
    condition1 = (b >= 130 and g >= 110 and r >= 90)  # Light colors (lowered threshold)
    condition2 = False  # HSV condition (not testing here)
    condition3 = False  # Hue condition (not testing here)
    
    is_sky = condition1 or condition2 or condition3
    
    print(f"Sky detection result: {is_sky}")
    print(f"  Light colors condition: {condition1}")
    print(f"    b >= 130: {b >= 130} ({b} >= 130)")
    print(f"    g >= 110: {g >= 110} ({g} >= 110)")
    print(f"    r >= 90:  {r >= 90} ({r} >= 90)")
    
    # Test if it would be classified as sand
    sand_condition = (r >= 130 and g >= 90 and b <= 110)
    print(f"\nSand detection: {sand_condition}")
    print(f"    b <= 110: {b <= 110} ({b} <= 110)")
    
    # Test if it would be classified as water
    water_condition = (b >= r + 15 and b >= g + 15 and b >= 60)
    print(f"\nWater detection: {water_condition}")
    print(f"    b >= r + 15: {b >= r + 15} ({b} >= {r + 15})")
    print(f"    b >= g + 15: {b >= g + 15} ({b} >= {g + 15})")
    
    if is_sky:
        print("\n✅ SUCCESS: Sky blue correctly detected as SKY!")
    else:
        print("\n❌ PROBLEM: Sky blue not detected as sky")

test_sky_detection()
