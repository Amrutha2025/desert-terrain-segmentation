# BACKGROUND OPTIONS FOR YOUR DASHBOARD
# Copy any of these background styles to replace the current one

# OPTION 1: Simple Desert Gradient (CURRENTLY APPLIED!)
background_1 = """
.stApp {
    background: linear-gradient(135deg, #f4e4c1 0%, #e8d4b0 25%, #d4a574 50%, #8b7355 75%, #6b5b45 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 2: Oasis with Palm Trees
background_2 = """
.stApp {
    background: url('https://images.unsplash.com/photo-1475924156734-496f6cac6ec1?w=1920&h=1080&fit=crop') center/cover no-repeat;
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}

.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0, 0, 0, 0.3);
    z-index: -1;
}
"""

# OPTION 3: Desert Canyon with Water
background_3 = """
.stApp {
    background: url('https://images.unsplash.com/photo-1451187580459-43490279c0fa?w=1920&h=1080&fit=crop') center/cover no-repeat;
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}

.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0, 0, 0, 0.3);
    z-index: -1;
}
"""

# OPTION 4: Desert Lake Landscape
background_4 = """
.stApp {
    background: url('https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=1920&h=1080&fit=crop') center/cover no-repeat;
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}

.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: rgba(0, 0, 0, 0.3);
    z-index: -1;
}
"""

# OPTION 2: Desert Terrain - Sand, Water, Rock (PERFECT FOR PROJECT!)
background_2 = """
.stApp {
    background: linear-gradient(135deg, #f4e4c1 0%, #e8d4b0 15%, #d4a574 30%, #8b7355 45%, #6b5b45 60%, #4a90e2 75%, #357abd 90%, #2e5266 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 3: Ocean Blue Gradient
background_3 = """
.stApp {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 25%, #7e8ba3 50%, #b8c6db 75%, #f5f7fa 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 4: Dark Professional
background_4 = """
.stApp {
    background: linear-gradient(135deg, #232526 0%, #414345 25%, #2c3e50 50%, #34495e 75%, #2c3e50 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 5: Tech Blue
background_5 = """
.stApp {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 25%, #2c5364 50%, #3a6073 75%, #16222a 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 6: Forest Green
background_6 = """
.stApp {
    background: linear-gradient(135deg, #134e5e 0%, #71b280 25%, #a8e063 50%, #76b852 75%, #8DC26F 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 7: Sunset Orange
background_7 = """
.stApp {
    background: linear-gradient(135deg, #ff6b6b 0%, #feca57 25%, #ff9ff3 50%, #ff6b9d 75%, #c44569 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 8: Simple Light
background_8 = """
.stApp {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 25%, #e0e5ec 50%, #dfe6e9 75%, #b2bec3 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

# OPTION 9: Dark Space
background_9 = """
.stApp {
    background: linear-gradient(135deg, #000428 0%, #004e92 25%, #1a1a2e 50%, #16213e 75%, #0f3460 100%);
    background-attachment: fixed;
    background-size: cover;
    margin: 0;
    padding: 0;
}
"""

print("🏜️ BACKGROUND OPTIONS:")
print("OPTION 1 - Simple Desert Gradient (CURRENTLY APPLIED!)")
print("OPTION 2 - Oasis with Palm Trees")
print("OPTION 3 - Desert Canyon with Water")
print("OPTION 4 - Desert Lake Landscape")
print("Currently applied: Clean desert gradient (no image)")
