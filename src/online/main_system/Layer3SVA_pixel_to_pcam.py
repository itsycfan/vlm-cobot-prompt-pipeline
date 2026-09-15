import json
import numpy as np
import cv2
from pathlib import Path
import glob

# -------------------------------------
# 1. Load calibration parameters
# -------------------------------------
# After moving runtime code into `code/online/`, this file now lives under
# `.../code/online/`. The calibration data, however, still resides in the
# project-level `code/data/Layer3SVA` directory. We therefore resolve the
# project root as the parent of this file's directory and build paths from
# there instead of from `Path(__file__).parent`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # .../code
calib_dir = PROJECT_ROOT / "data" / "Layer3SVA"

# Load Q matrix
calib_file = calib_dir / "calibration.json"
with open(calib_file, "r") as f:
    calib = json.load(f)

Q = np.array(calib["Q"])
print("Q matrix loaded")

# Load rectification maps
map1_l = np.load(str(calib_dir / "map1_l.npy"))
map2_l = np.load(str(calib_dir / "map2_l.npy"))
map1_r = np.load(str(calib_dir / "map1_r.npy"))
map2_r = np.load(str(calib_dir / "map2_r.npy"))
print("Rectification maps loaded")

# -------------------------------------
# 2. Load and rectify images
# -------------------------------------
image_dir = calib_dir / "pair_frame_test"

# Find left and right images
left_files = sorted(glob.glob(str(image_dir / "*left*.jpg")))
right_files = sorted(glob.glob(str(image_dir / "*right*.jpg")))

if not left_files or not right_files:
    print(f"Error: Could not find left/right images in {image_dir}")
    exit()

# Load first pair
left_img = cv2.imread(left_files[0])
right_img = cv2.imread(right_files[0])

if left_img is None or right_img is None:
    print("Error: Could not load images")
    exit()

# Rectify images
left_rect = cv2.remap(left_img, map1_l, map2_l, cv2.INTER_LINEAR)
right_rect = cv2.remap(right_img, map1_r, map2_r, cv2.INTER_LINEAR)

# Combine images side by side for display
h, w = left_rect.shape[:2]
combined = np.hstack([left_rect, right_rect])

print(f"\nRectified image size: {w} x {h}")
print("Instructions:")
print("  - Click on LEFT image to select left point")
print("  - Click on RIGHT image to select right point")
print("  - Press 'r' to reset points")
print("  - Press 'q' to quit")

# -------------------------------------
# 3. Mouse callback for point selection
# -------------------------------------
left_point = None
right_point = None
display_img = combined.copy()

def mouse_callback(event, x, y, flags, param):
    global left_point, right_point, display_img
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if x < w:
            # Click on left image
            left_point = (x, y)
            print(f"Left point selected: ({x}, {y})")
        else:
            # Click on right image
            right_point = (x - w, y)
            print(f"Right point selected: ({x - w}, {y})")
        
        # Update display
        display_img = combined.copy()
        if left_point:
            cv2.circle(display_img, left_point, 5, (0, 255, 0), -1)
            cv2.putText(display_img, f"L: {left_point}", 
                       (left_point[0] + 10, left_point[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if right_point:
            cv2.circle(display_img, (right_point[0] + w, right_point[1]), 5, (0, 0, 255), -1)
            cv2.putText(display_img, f"R: {right_point}", 
                       (right_point[0] + w + 10, right_point[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Compute 3D if both points are selected
        if left_point and right_point:
            xl, yl = left_point
            xr, yr = right_point
            
            # Check if y coordinates are similar (rectified images should have same y)
            if abs(yl - yr) > 3:
                print(f"Warning: y coordinates differ by {abs(yl - yr)} pixels")
            
            # Calculate disparity
            d = xl - xr
            print(f"Disparity: {d}")
            
            # Compute 3D coordinate using Q matrix
            point_4d = Q @ np.array([xl, yl, d, 1.0])
            X = point_4d[0] / point_4d[3]
            Y = point_4d[1] / point_4d[3]
            Z = point_4d[2] / point_4d[3]
            
            print(f"3D coordinate:")
            print(f"  X = {X:.3f}")
            print(f"  Y = {Y:.3f}")
            print(f"  Z = {Z:.3f}")
            print()

# -------------------------------------
# 4. Main loop
# -------------------------------------
cv2.namedWindow('Rectified Images')
cv2.setMouseCallback('Rectified Images', mouse_callback)

while True:
    cv2.imshow('Rectified Images', display_img)
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord('r'):
        left_point = None
        right_point = None
        display_img = combined.copy()
        print("Points reset")

cv2.destroyAllWindows()
