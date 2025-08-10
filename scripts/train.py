import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from datasets.ganpati_coco_dataset import GanpatiCocoDataset, get_transform

def get_data_loaders(batch_size=2):
    # Paths to images and annotations
    images_dir = "data/processed/"
    annotation_file = "data/annotations/instances.json"

    # Dataset with transforms (only ToTensor here)
    dataset = GanpatiCocoDataset(images_dir, annotation_file, transforms=get_transform(train=True))
    
    # For simplicity, no validation split here. You can split if needed.
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))

    return data_loader
def get_model_instance_segmentation(num_classes):
    # Load pre-trained Mask R-CNN model
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)

    # Replace box predictor head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Replace mask predictor head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)

    return model
def train_one_epoch(model, optimizer, data_loader, device):
    model.train()
    total_loss = 0

    for images, targets in data_loader:
        images = list(img.to(device) for img in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

    return total_loss / len(data_loader)
def main():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # Define number of classes
    num_classes = 7  # 5 parts + background

    # Get model and move to device
    model = get_model_instance_segmentation(num_classes)
    model.to(device)

    # Prepare data loader
    data_loader = get_data_loaders(batch_size=2)

    # Define optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    num_epochs = 10

    for epoch in range(num_epochs):
        loss = train_one_epoch(model, optimizer, data_loader, device)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss:.4f}")

    # Save the trained model checkpoint
    torch.save(model.state_dict(), "ganpati_maskrcnn.pth")
    print("Training complete. Model saved as ganpati_maskrcnn.pth")

if __name__ == "__main__":
    main()
