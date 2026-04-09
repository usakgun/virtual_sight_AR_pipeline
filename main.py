import cv2
import numpy as np
import os

def orderPoints(pts):
    rect = np.zeros((4, 2), dtype="float32")
    pts = pts.reshape(4, 2)
    
    x_sorted = pts[np.argsort(pts[:, 0])]
    left_points = x_sorted[:2]
    right_points = x_sorted[2:]
    
    left_points = left_points[np.argsort(left_points[:, 1])]
    rect[0] = left_points[0]
    rect[3] = left_points[1]
    
    right_points = right_points[np.argsort(right_points[:, 1])]
    rect[1] = right_points[0]
    rect[2] = right_points[1]
    
    return rect

bg_dir = "backgrounds"
poster_dir = "posters"
out_dir = "outputs"

hsv_limits = {
    "bg1.jpg": {"lower": np.array([0, 0, 180]), "upper": np.array([180, 50, 255])},
    "bg2.jpg": {"lower": np.array([0, 0, 170]), "upper": np.array([180, 50, 255])},
    "bg3.jpg": {"lower": np.array([0, 0, 180]), "upper": np.array([180, 50, 255])},
    "bg4.jpg": {"lower": np.array([0, 0, 190]), "upper": np.array([180, 50, 255])},
    "bg5.jpg": {"lower": np.array([0, 0, 140]), "upper": np.array([180, 70, 255])} 
}

bg_images = [f for f in os.listdir(bg_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
poster_images = [f for f in os.listdir(poster_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for bg_file in bg_images:
    bg_path = os.path.join(bg_dir, bg_file)
    background = cv2.imread(bg_path)
    
    if background is None:
        continue
        
    hsv_img = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)
    
    lower_color = hsv_limits[bg_file]["lower"]
    upper_color = hsv_limits[bg_file]["upper"]
    
    binary_mask = cv2.inRange(hsv_img, lower_color, upper_color)
    
    kernel = np.ones((7, 7), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        print(f"Skipping {bg_file}: No billboard found.")
        continue
        
    largest_contour = max(contours, key=cv2.contourArea)
    
    perimeter = cv2.arcLength(largest_contour, True)
    epsilon = 0.05 * perimeter
    approx_corners = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    if len(approx_corners) != 4:
        print(f"Skipping {bg_file}: Found {len(approx_corners)} corners instead of 4.")
        continue
        
    ordered_corners = orderPoints(approx_corners)
    
    for poster_file in poster_images:
        poster_path = os.path.join(poster_dir, poster_file)
        poster = cv2.imread(poster_path)
        
        if poster is None:
            continue

        bg_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        poster_gray = cv2.cvtColor(poster, cv2.COLOR_BGR2GRAY)
        
        inverse_mask = cv2.bitwise_not(binary_mask)
        bg_mean_brightness = cv2.mean(bg_gray, mask=inverse_mask)[0]
        poster_mean_brightness = cv2.mean(poster_gray)[0]
        
        bg_mean_norm = max(bg_mean_brightness / 255.0, 0.00001)
        poster_mean_norm = max(poster_mean_brightness / 255.0, 0.00001)
        
        gamma = np.log(bg_mean_norm) / np.log(poster_mean_norm)
        
        poster_normalized = poster.astype(np.float32) / 255.0
        corrected_poster = np.power(poster_normalized, gamma) * 255.0
        corrected_poster = np.clip(corrected_poster, 0, 255).astype(np.uint8)
        
        height, width = corrected_poster.shape[:2]
        
        poster_corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype="float32")
        
        matrix = cv2.getPerspectiveTransform(poster_corners, ordered_corners)
        warped_poster = cv2.warpPerspective(corrected_poster, matrix, (background.shape[1], background.shape[0]))
        
        billboard_mask = np.zeros((background.shape[0], background.shape[1]), dtype=np.uint8)
        cv2.fillConvexPoly(billboard_mask, ordered_corners.astype(int), 255)
        
        billboard_mask_inv = cv2.bitwise_not(billboard_mask)
        bg_hole = cv2.bitwise_and(background, background, mask=billboard_mask_inv)
        
        final_result = cv2.add(bg_hole, warped_poster)
        
        out_name = f"{bg_file.split('.')[0]}_{poster_file.split('.')[0]}.jpg"
        cv2.imwrite(os.path.join(out_dir, out_name), final_result)
        print(f"Generated: {out_name}")