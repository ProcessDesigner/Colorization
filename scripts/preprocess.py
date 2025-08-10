import os
from PIL import Image


input_folder = "data/raw"           # Folder where your original unprocessed images are stored
output_folder = "data/processed"    # Folder where resized/preprocessed images will be saved

# Create output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Process each image file in the input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):  # Handle common image formats
        file_path = os.path.join(input_folder, filename)
        try:
            img = Image.open(file_path)
            img = img.convert("RGB")  # Ensure RGB format
            img = img.resize((512, 512))  # Resize to 512x512
            save_path = os.path.join(output_folder, filename)
            img.save(save_path)
            print(f"Processed and saved: {filename}")
        except Exception as e:
            print(f"Failed to process {filename}: {e}")
