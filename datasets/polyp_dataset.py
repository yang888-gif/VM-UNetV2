"""
Dataset module for VM-UNetV2 training
Automatically splits data into train/val/test sets
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import random
from sklearn.model_selection import train_test_split


class PolypDataset(Dataset):
    """
    Polyp segmentation dataset (CVC-ClinicDB)
    
    Data structure:
        data_path/
            images/
                1.png, 2.png, ...
            masks/
                1.png, 2.png, ...
    """
    
    def __init__(
        self,
        data_path: str,
        split: str = 'train',
        transform=None,
        image_size: int = 256,
        split_ratios: tuple = (0.7, 0.15, 0.15),
        seed: int = 42,
    ):
        """
        Args:
            data_path: Path to data directory containing 'images' and 'masks' folders
            split: 'train', 'val', or 'test'
            transform: Optional transform to be applied on images
            image_size: Target image size (square)
            split_ratios: (train, val, test) ratios, must sum to 1.0
            seed: Random seed for reproducibility
        """
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.image_size = image_size
        self.split_ratios = split_ratios
        self.seed = seed
        
        self.images_dir = os.path.join(data_path, 'images')
        self.masks_dir = os.path.join(data_path, 'masks')
        
        if not os.path.exists(self.images_dir):
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not os.path.exists(self.masks_dir):
            raise FileNotFoundError(f"Masks directory not found: {self.masks_dir}")
        
        self.image_files = sorted([
            f for f in os.listdir(self.images_dir) 
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.images_dir}")
        
        self.indices = self._split_dataset()
        
    def _split_dataset(self):
        """Split dataset into train/val/test sets"""
        all_indices = list(range(len(self.image_files)))
        
        train_val_indices, test_indices = train_test_split(
            all_indices, 
            test_size=self.split_ratios[2],
            random_state=self.seed
        )
        
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=self.split_ratios[1] / (self.split_ratios[0] + self.split_ratios[1]),
            random_state=self.seed
        )
        
        if self.split == 'train':
            return train_indices
        elif self.split == 'val':
            return val_indices
        elif self.split == 'test':
            return test_indices
        else:
            raise ValueError(f"Unknown split: {self.split}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image_name = self.image_files[real_idx]
        
        image_path = os.path.join(self.images_dir, image_name)
        mask_name = image_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.masks_dir, mask_name)
        
        image = Image.open(image_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        if image.size[0] != self.image_size or image.size[1] != self.image_size:
            image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        if mask.size[0] != self.image_size or mask.size[1] != self.image_size:
            mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
            image = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(image)
        
        mask = torch.from_numpy(np.array(mask)).float() / 255.0
        mask = mask.unsqueeze(0)
        
        return {
            'image': image,
            'mask': mask,
            'filename': image_name
        }


def get_transforms(split: str = 'train', image_size: int = 256):
    """
    Get transforms for different splits
    
    Args:
        split: 'train', 'val', or 'test'
        image_size: Target image size
    
    Returns:
        torchvision transforms
    """
    if split == 'train':
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_dataloaders(
    data_path: str,
    batch_size: int = 16,
    image_size: int = 256,
    num_workers: int = 4,
    split_ratios: tuple = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict:
    """
    Create dataloaders for train/val/test sets
    
    Args:
        data_path: Path to data directory
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of workers for data loading
        split_ratios: (train, val, test) ratios
        seed: Random seed
    
    Returns:
        Dictionary containing 'train', 'val', 'test' dataloaders
    """
    dataloaders = {}
    
    for split in ['train', 'val', 'test']:
        dataset = PolypDataset(
            data_path=data_path,
            split=split,
            transform=get_transforms(split, image_size),
            image_size=image_size,
            split_ratios=split_ratios,
            seed=seed,
        )
        
        shuffle = (split == 'train')
        drop_last = (split == 'train')
        
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=drop_last,
        )
        
        print(f"{split.capitalize()} set: {len(dataset)} samples, {len(dataloaders[split])} batches")
    
    return dataloaders


def get_data_info(data_path: str) -> dict:
    """
    Get information about the dataset
    
    Args:
        data_path: Path to data directory
    
    Returns:
        Dictionary with dataset information
    """
    images_dir = os.path.join(data_path, 'images')
    masks_dir = os.path.join(data_path, 'masks')
    
    image_files = [
        f for f in os.listdir(images_dir) 
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ]
    
    return {
        'total_samples': len(image_files),
        'data_path': data_path,
        'images_dir': images_dir,
        'masks_dir': masks_dir,
    }