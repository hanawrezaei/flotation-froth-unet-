"""
PyTorch Dataset for Bubble Segmentation
=========================================
Loads pre-extracted bubble images and binary masks.
"""

import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms


class BubbleSegDataset(Dataset):
    """
    Dataset of individual bubble crops with corresponding binary masks.

    Directory structure expected:
        img_dir/   bubble_00000.png, bubble_00001.png, ...
        mask_dir/  mask_00000.png,   mask_00001.png,   ...
    """

    def __init__(self, img_dir: str, mask_dir: str, size: int = 128):
        self.img_dir  = img_dir
        self.mask_dir = mask_dir
        self.files    = sorted(os.listdir(img_dir))
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        img_name  = self.files[index]
        mask_name = img_name.replace("bubble_", "mask_")

        image = Image.open(os.path.join(self.img_dir,  img_name)).convert("RGB")
        mask  = Image.open(os.path.join(self.mask_dir, mask_name)).convert("L")

        image = self.transform(image)
        mask  = self.transform(mask)
        mask  = (mask > 0.5).float()

        return image, mask


def get_dataloaders(
    train_img_dir:  str = "bubble_data/train/images",
    train_mask_dir: str = "bubble_data/train/masks",
    test_img_dir:   str = "bubble_data/test/images",
    test_mask_dir:  str = "bubble_data/test/masks",
    train_samples:  int = 1000,
    test_samples:   int = 500,
    batch_size:     int = 64,
    seed:           int = 42,
):
    """
    Build train and test DataLoaders with random subsampling for efficiency.

    Args:
        train_samples: Number of training samples to use (random subset).
        test_samples:  Number of test samples to use (random subset).
        seed:          Random seed for reproducibility.
    """
    random.seed(seed)

    train_dataset = BubbleSegDataset(train_img_dir, train_mask_dir)
    test_dataset  = BubbleSegDataset(test_img_dir,  test_mask_dir)

    train_indices = random.sample(range(len(train_dataset)), min(train_samples, len(train_dataset)))
    test_indices  = random.sample(range(len(test_dataset)),  min(test_samples,  len(test_dataset)))

    train_loader = DataLoader(Subset(train_dataset, train_indices), batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(Subset(test_dataset,  test_indices),  batch_size=batch_size, shuffle=False)

    print(f"Train samples: {len(train_indices)} | Test samples: {len(test_indices)}")
    return train_loader, test_loader, train_dataset, test_dataset
