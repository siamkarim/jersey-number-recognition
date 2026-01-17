"""
Data loader for temporal jersey number recognition
Handles sequence-based loading with digit-level labels
"""
import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import random
from utils import parse_jersey_number


class JerseyNumberDataset(Dataset):
    """
    Dataset for temporal jersey number sequences.
    
    Structure:
        dataset_root/
            <jersey_number>/
                <sequence_id>/
                    <sub_id>/
                        frame_1.jpg
                        frame_2.jpg
                        ...
                        frame_n_anchor.jpg
    """
    
    def __init__(self, root_dir, transform=None, sequence_length=8, use_anchor=True, mode='train'):
        """
        Args:
            root_dir: Root directory of the dataset
            transform: Image transformations to apply
            sequence_length: Number of frames to sample from each sequence
            use_anchor: Whether to include anchor frame in training
            mode: 'train', 'val', or 'test'
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.sequence_length = sequence_length
        self.use_anchor = use_anchor
        self.mode = mode
        
        # Collect all sequences
        self.sequences = []
        self.labels = []
        
        # Iterate through class folders
        for class_folder in sorted(self.root_dir.iterdir()):
            if not class_folder.is_dir():
                continue
            
            jersey_number = class_folder.name
            tens, units = parse_jersey_number(jersey_number)
            
            # Iterate through sequence folders
            for seq_folder in class_folder.iterdir():
                if not seq_folder.is_dir():
                    continue
                
                # Check for sub-folders (0, 1, etc.)
                sub_folders = [f for f in seq_folder.iterdir() if f.is_dir()]
                
                if sub_folders:
                    # Has sub-folders, process each
                    for sub_folder in sub_folders:
                        frames = self._get_frames(sub_folder)
                        if len(frames) > 0:
                            self.sequences.append(frames)
                            self.labels.append((tens, units))
                else:
                    # No sub-folders, process sequence folder directly
                    frames = self._get_frames(seq_folder)
                    if len(frames) > 0:
                        self.sequences.append(frames)
                        self.labels.append((tens, units))
        
        print(f"Loaded {len(self.sequences)} sequences from {root_dir}")
    
    def _get_frames(self, folder):
        """Get all frame paths from a folder"""
        frames = []
        anchor = None
        
        for img_file in sorted(folder.glob('*.jpg')):
            if 'anchor' in img_file.name:
                anchor = img_file
            else:
                frames.append(img_file)
        
        # Optionally include anchor
        if self.use_anchor and anchor is not None:
            frames.append(anchor)
        
        return frames
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """
        Returns:
            frames: Tensor of shape (sequence_length, C, H, W)
            tens_label: Integer 0-9
            units_label: Integer 0-9
        """
        frame_paths = self.sequences[idx]
        tens, units = self.labels[idx]
        
        # Sample frames
        if len(frame_paths) >= self.sequence_length:
            # Randomly sample if we have more frames than needed
            if self.mode == 'train':
                sampled_paths = random.sample(frame_paths, self.sequence_length)
            else:
                # For val/test, use evenly spaced frames
                indices = torch.linspace(0, len(frame_paths) - 1, self.sequence_length).long()
                sampled_paths = [frame_paths[i] for i in indices]
        else:
            # Repeat frames if we have fewer than needed
            sampled_paths = frame_paths * (self.sequence_length // len(frame_paths) + 1)
            sampled_paths = sampled_paths[:self.sequence_length]
        
        # Load and transform frames
        frames = []
        for frame_path in sampled_paths:
            img = Image.open(frame_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        
        # Stack frames: (T, C, H, W)
        frames = torch.stack(frames)
        
        return frames, torch.tensor(tens, dtype=torch.long), torch.tensor(units, dtype=torch.long)


def get_transforms(img_size=112, augment=True):
    """
    Get image transformations
    
    Args:
        img_size: Target image size
        augment: Whether to apply data augmentation
    """
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def create_data_loaders(data_dir, batch_size=16, sequence_length=8, img_size=112, 
                        train_split=0.8, num_workers=4):
    """
    Create train and validation data loaders
    
    Args:
        data_dir: Root directory of dataset
        batch_size: Batch size
        sequence_length: Number of frames per sequence
        img_size: Image size
        train_split: Fraction of data for training
        num_workers: Number of worker processes
    
    Returns:
        train_loader, val_loader
    """
    # Create full dataset
    full_dataset = JerseyNumberDataset(
        root_dir=data_dir,
        transform=get_transforms(img_size, augment=False),
        sequence_length=sequence_length,
        mode='train'
    )
    
    # Split into train and validation
    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply different transforms
    train_dataset.dataset.transform = get_transforms(img_size, augment=True)
    train_dataset.dataset.mode = 'train'
    
    val_dataset.dataset.transform = get_transforms(img_size, augment=False)
    val_dataset.dataset.mode = 'val'
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test the data loader
    data_dir = 'temporal_jersey_nr_recognition_dataset_subset'
    
    dataset = JerseyNumberDataset(
        root_dir=data_dir,
        transform=get_transforms(112, augment=False),
        sequence_length=8
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test loading a sample
    frames, tens, units = dataset[0]
    print(f"Frames shape: {frames.shape}")
    print(f"Tens digit: {tens}, Units digit: {units}")
    print(f"Jersey number: {tens * 10 + units}")
