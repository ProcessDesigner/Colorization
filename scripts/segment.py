import os
import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# Folders
input_folder = "data/processed"
output_folder = "data/segmented"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Load the pretrained Mask R-CNN model
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Move model to GPU if available
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# Simple function to visualize mask on image and save
def save_mask_overlay(image, masks, save_path, threshold=0.5):
    # Create an RGBA overlay of masks on image
    image_np = np.array(image).copy()
    mask_combined = np.zeros(image_np.shape[:2], dtype=bool)

    # Combine all masks above the threshold
    for m in masks:
        mask = m[0] > threshold
        mask_combined = mask_combined | mask.cpu().numpy()

    # Color for overlay red
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 255  # Red channel

    # Overlay mask with transparency
    overlay = image_np.copy()
    overlay[mask_combined] = (overlay[mask_combined] * 0.5 + red_mask[mask_combined] * 0.5).astype(np.uint8)

    # Save the overlay image
    result = Image.fromarray(overlay)
    result.save(save_path)

# Process all images in the input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(input_folder, filename)
        img = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img).to(device)

        with torch.no_grad():
            preds = model([img_tensor])

        # preds is a list with one dict element
        masks = preds[0]['masks']

        save_path = os.path.join(output_folder, filename)
        save_mask_overlay(img, masks, save_path)

        print(f"Processed and saved segmentation overlay for: {filename}")
