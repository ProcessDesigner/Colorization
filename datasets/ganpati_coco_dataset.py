import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from pycocotools.coco import COCO
import torchvision.transforms as T

class GanpatiCocoDataset(Dataset):
    def __init__(self, images_dir, annotation_file, transforms=None):
        """
        Args:
            images_dir (str): Path to directory with images.
            annotation_file (str): Path to COCO JSON annotation file.
            transforms (callable, optional): Optional image transforms.
        """
        self.images_dir = images_dir
        self.coco = COCO(annotation_file)
        self.image_ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        annotation_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(annotation_ids)

       
        img_info = self.coco.loadImgs(image_id)[0]
        path = img_info['file_name']
        img = Image.open(os.path.join(self.images_dir, path)).convert("RGB")

        masks = []
        boxes = []
        labels = []

        for ann in annotations:
           
            mask = self.coco.annToMask(ann)
            masks.append(mask)

           
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])

            labels.append(ann['category_id'])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        masks = torch.as_tensor(masks, dtype=torch.uint8)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        image_id_tensor = torch.tensor([image_id])

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": image_id_tensor
        }

        if self.transforms:
            img = self.transforms(img)

        return img, target

    def __len__(self):
        return len(self.image_ids)


def get_transform(train=True):
    transforms = []
    transforms.append(T.ToTensor())

    return T.Compose(transforms)
