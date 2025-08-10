import torch
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from datasets.ganpati_coco_dataset import GanpatiCocoDataset, get_transform

# Load device and model setup (assuming model function defined or imported)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
num_classes = 7  # Update according to your classes

def get_model_instance_segmentation(num_classes):
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model

model = get_model_instance_segmentation(num_classes)
model.load_state_dict(torch.load("ganpati_maskrcnn.pth", map_location=device))
model.to(device)
model.eval()

# Prepare your test dataset
test_dataset = GanpatiCocoDataset('data/processed/', 'data/annotations/instances.json', transforms=get_transform(train=False))

# Visualization function
def visualize_prediction(img, prediction, threshold=0.5):
    masks = prediction['masks'].cpu().detach().numpy()
    labels = prediction['labels'].cpu().detach().numpy()
    scores = prediction['scores'].cpu().detach().numpy()

    img_np = np.array(img)
    plt.figure(figsize=(10,10))
    plt.imshow(img_np)

    for i in range(len(masks)):
        if scores[i] > threshold:
            mask = masks[i, 0]
            color = np.random.rand(3)
            img_np[mask > 0.5] = img_np[mask > 0.5] * 0.5 + color * 0.5 * 255

    plt.imshow(img_np.astype(np.uint8))
    plt.axis('off')
    plt.show()

# Run on a single test image and visualize
img, _ = test_dataset[0]
img_input = [img.to(device)]
with torch.no_grad():
    prediction = model(img_input)[0]

img_pil = T.ToPILImage()(img)
visualize_prediction(img_pil, prediction, threshold=0.5)
