"""
Utility functions for jersey number recognition
"""
import torch
import numpy as np
import random
from pathlib import Path


def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_jersey_number(class_name):
    """
    Parse jersey number from class name and return tens and units digits.
    
    Args:
        class_name: String representing jersey number (e.g., '4', '49', '88')
    
    Returns:
        tuple: (tens_digit, units_digit) where each is an integer 0-9
    
    Examples:
        '4' -> (0, 4)
        '49' -> (4, 9)
        '88' -> (8, 8)
    """
    num = int(class_name)
    tens = num // 10
    units = num % 10
    return tens, units


def digits_to_number(tens, units):
    """
    Convert tens and units digits back to jersey number.
    
    Args:
        tens: Integer 0-9 representing tens digit
        units: Integer 0-9 representing units digit
    
    Returns:
        int: Jersey number (0-99)
    """
    return tens * 10 + units


def count_parameters(model):
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
