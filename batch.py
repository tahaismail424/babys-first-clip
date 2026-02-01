from datasets import load_dataset
from torch.utils.data import IterableDataset
from typing import Literal
from torchvision import transforms
import random
from PIL import Image
import os
import json

Split = Literal["train", "test"]

class RandomShorterSideResize:
    """Resize so that shorter side == U(low, high), preserving aspect ratio."""
    def __init__(self, low=256, high=480, interpolation=Image.BILINEAR):
        self.low = low
        self.high = high
        self.interpolation = interpolation

    def __call__(self, img):
        target = random.randint(self.low, self.high) # inclusive
        w, h = img.size
        if w <= h:
            new_w = target
            new_h = int(round(h * (target / w)))
        else:
            new_h = target
            new_w = int(round(w * (target / h)))
        return img.resize((new_w, new_h), self.interpolation)

image_transformer = transforms.Compose([
    RandomShorterSideResize(256, 480),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(224),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4), # common default
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ImageDataset(IterableDataset):
    def __init__(self, split: Split = "train", use_local_classlist=True, hf_token=None):
        super().__init__()
        if split not in {"train", "test"}:
            raise ValueError("split must be of type 'train' or 'test'")
        
        # set hf token
        if "HF_TOKEN" not in os.environ and hf_token:
            os.environ["HF_TOKEN"] = hf_token
        
        # use local classlist if it exist, otherwise will have to retrievef
        filepath = "data/imagenet_classes.json"
        if use_local_classlist and os.path.isfile(filepath):
            with open(filepath, 'r') as f:
                class_idx = json.load(f)
        else:
            print('local classlist not found - retrieving unique classes')
            class_iter = load_dataset("gmongaras/Imagenet21K_Recaption", split='train', streaming=True, columns=["class"])
            classes = set()
            
            for item in class_iter:
                classes.add(item["class"])
            class_idx = {c:i for c, i in enumerate(classes)}
            with open (filepath, 'w') as f:
                json.dump(class_idx, f)
        self.class_idx = class_idx
        self.dataset_iter = load_dataset("gmongaras/Imagenet21K_Recaption", split='train', streaming=True)

    def __iter__(self):
        for item in self.dataset_iter:
            image = item["image"]
            image = image_transformer(image)
            class_ = item["class"]
            class_idx = self.class_idx[class_]
            yield image, class_idx
