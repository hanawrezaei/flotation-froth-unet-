"""
Bubble Extraction and Preprocessing
=====================================
Extracts individual bubble instances from annotated froth flotation images.
Annotation format: LabelMe JSON with polygon shapes labeled 'froth'.
"""

import os
import json
import cv2
import numpy as np
import tifffile as tiff


def extract_bubbles_with_masks(
    data_dir: str,
    output_img_dir: str,
    output_mask_dir: str,
    size: int = 128,
    margin: int = 10
) -> int:
    """
    Extract individual bubble crops and binary masks from annotated images.

    Args:
        data_dir:        Directory containing .tiff images and LabelMe .json files.
        output_img_dir:  Directory to save cropped bubble images.
        output_mask_dir: Directory to save corresponding binary masks.
        size:            Output image size (square). Default: 128.
        margin:          Padding (pixels) added around each bubble bounding box.

    Returns:
        Total number of bubbles extracted.
    """
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)
    count = 0

    for file in sorted(os.listdir(data_dir)):
        if not (file.endswith(".tiff") or file.endswith(".tif")):
            continue

        json_file = file.replace(".tiff", ".json").replace(".tif", ".json")
        json_path = os.path.join(data_dir, json_file)
        if not os.path.exists(json_path):
            continue

        # Load image
        image = tiff.imread(os.path.join(data_dir, file))
        image = np.array(image, dtype=np.uint8)
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)

        h, w = image.shape[:2]

        # Load annotations
        with open(json_path, "r") as f:
            annotations = json.load(f)

        for shape in annotations["shapes"]:
            if shape["label"].lower() != "froth":
                continue

            points = np.array(shape["points"], dtype=np.int32)
            x, y, bw, bh = cv2.boundingRect(points)

            # Add margin, clip to image bounds
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(w, x + bw + margin)
            y2 = min(h, y + bh + margin)

            # Crop bubble image
            bubble_img = image[y1:y2, x1:x2]
            bubble_img = cv2.resize(bubble_img, (size, size))

            # Build binary mask
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [points], 255)
            bubble_mask = mask[y1:y2, x1:x2]
            bubble_mask = cv2.resize(bubble_mask, (size, size))

            # Save
            cv2.imwrite(os.path.join(output_img_dir,  f"bubble_{count:05d}.png"), bubble_img)
            cv2.imwrite(os.path.join(output_mask_dir, f"mask_{count:05d}.png"),   bubble_mask)
            count += 1

    print(f"Extracted {count} bubbles from {data_dir}")
    return count


if __name__ == "__main__":
    print("Extracting train set...")
    extract_bubbles_with_masks("train1", "bubble_data/train/images", "bubble_data/train/masks")

    print("Extracting test set...")
    extract_bubbles_with_masks("test1", "bubble_data/test/images", "bubble_data/test/masks")
