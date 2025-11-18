import os
from PIL import Image   
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class VOCDataset(Dataset):
    def __init__(self, image_paths, annotations, transform=None):
        '''
        Args:
            image_paths (list): List of file paths to images.
            annotations (list): List of parsed annotations corresponding to images.
            transform (callable, optional): Optional transform to be applied on an image.
        '''
        self.image_paths = image_paths
        self.annotations = annotations
        self.transform = transform if transform else T.ToTensor()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        # Get corresponding annotations
        target = self.annotations[idx]

        return image, target