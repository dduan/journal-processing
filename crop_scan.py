import cv2
import numpy as np
import os
import argparse
from glob import glob
from tqdm import tqdm
from scipy.signal import savgol_filter

def detect_bounds(img, padding=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # Contour bounding box
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x_min, y_min, x_max, y_max = img.shape[1], img.shape[0], 0, 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)

    # Refine left edge using brightness profile
    col_sums = np.mean(gray, axis=0)
    smoothed = savgol_filter(col_sums, 51, 3)
    gradient = np.gradient(smoothed[:150])
    left_index = np.argmax(gradient)  # sharpest upward jump
    x_min = max(x_min, left_index)

    # Refine bottom edge using row intensity
    row_sums = np.mean(gray, axis=1)
    for i in reversed(range(len(row_sums))):
        if row_sums[i] < 245:
            y_max = min(y_max, i)
            break

    # Apply padding
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(img.shape[1], x_max + padding)
    y_max = min(img.shape[0], y_max + padding)

    return x_min, y_min, x_max, y_max

def find_common_crop_box(image_paths):
    lefts, tops, rights, bottoms = [], [], [], []

    for path in tqdm(image_paths, desc="Analyzing bounds"):
        img = cv2.imread(path)
        x1, y1, x2, y2 = detect_bounds(img)
        lefts.append(x1)
        tops.append(y1)
        rights.append(x2)
        bottoms.append(y2)

    # Conservative shared crop box
    x1 = int(np.percentile(lefts, 10))     # safe left
    y1 = int(np.percentile(tops, 10))      # safe top
    x2 = int(np.percentile(rights, 90))    # safe right
    y2 = int(np.percentile(bottoms, 90))   # safe bottom

    return x1, y1, x2, y2

def crop_and_save(image_paths, crop_box, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    x1, y1, x2, y2 = crop_box

    for path in tqdm(image_paths, desc="Cropping images"):
        img = cv2.imread(path)
        cropped = img[y1:y2, x1:x2]
        out_path = os.path.join(output_folder, os.path.basename(path))

        ext = os.path.splitext(out_path)[1].lower()
        if ext in [".jpg", ".jpeg"]:
            cv2.imwrite(out_path, cropped, [cv2.IMWRITE_JPEG_QUALITY, 80])
        elif ext == ".png":
            cv2.imwrite(out_path, cropped, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        else:
            cv2.imwrite(out_path, cropped)

def main():
    parser = argparse.ArgumentParser(description="Smartly crop notebook scans.")
    parser.add_argument("--input", required=True, help="Input folder with PNG/JPEG images")
    parser.add_argument("--output", required=True, help="Output folder for cropped images")
    args = parser.parse_args()

    image_paths = sorted(glob(os.path.join(args.input, "*.png")) +
                         glob(os.path.join(args.input, "*.jpg")) +
                         glob(os.path.join(args.input, "*.jpeg")))

    if not image_paths:
        print("No images found in input folder.")
        return

    crop_box = find_common_crop_box(image_paths)
    print(f"📐 Final shared crop box: {crop_box}")
    crop_and_save(image_paths, crop_box, args.output)
    print("✅ Done.")

if __name__ == "__main__":
    main()
