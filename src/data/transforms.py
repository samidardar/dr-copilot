"""
Data transforms and augmentation for Diabetic Retinopathy detection.
"""

import torch
from torchvision import transforms
from typing import Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


def get_train_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    horizontal_flip_prob: float = 0.5,
    vertical_flip_prob: float = 0.3,
    rotation_degrees: int = 15,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2
) -> A.Compose:
    """
    Get training transforms with data augmentation.
    
    Uses Albumentations for efficient augmentation.
    
    Args:
        image_size: Target image size (square)
        mean: Normalization mean (ImageNet default)
        std: Normalization std (ImageNet default)
        horizontal_flip_prob: Probability of horizontal flip
        vertical_flip_prob: Probability of vertical flip
        rotation_degrees: Max rotation angle
        brightness_limit: Brightness variation range
        contrast_limit: Contrast variation range
        
    Returns:
        Albumentations Compose object
    """
    transform = A.Compose([
        # Resize
        A.Resize(image_size, image_size),
        
        # Geometric augmentations
        A.HorizontalFlip(p=horizontal_flip_prob),
        A.VerticalFlip(p=vertical_flip_prob),
        A.Rotate(limit=rotation_degrees, p=0.5),
        
        # Color augmentations (subtle for medical images)
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=1.0
            ),
            A.RandomGamma(gamma_limit=(90, 110), p=1.0),
        ], p=0.3),
        
        # Mild noise (simulates image quality variations)
        A.OneOf([
            A.GaussNoise(var_limit=(5.0, 20.0), p=1.0),
            A.ISONoise(intensity=(0.1, 0.3), p=1.0),
        ], p=0.2),
        
        # Blur (simulates focus variations)
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),
        
        # Normalization
        A.Normalize(mean=mean, std=std),
        
        # Convert to tensor
        ToTensorV2(),
    ])
    
    return transform


def get_val_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> A.Compose:
    """
    Get validation/test transforms (no augmentation).
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose object
    """
    transform = A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])
    
    return transform


def get_test_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> A.Compose:
    """
    Get test transforms (same as validation).
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose object
    """
    return get_val_transforms(image_size, mean, std)


# Alternative: torchvision transforms (if preferred)
def get_train_transforms_torchvision(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> transforms.Compose:
    """Training transforms using torchvision (alternative to Albumentations)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def get_val_transforms_torchvision(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> transforms.Compose:
    """Validation transforms using torchvision."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
