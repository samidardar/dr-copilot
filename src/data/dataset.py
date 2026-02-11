"""
PyTorch Dataset classes for Diabetic Retinopathy detection.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from typing import Tuple, Optional, Callable, Dict
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split


class RetinopathyDataset(Dataset):
    """
    Generic Dataset for Diabetic Retinopathy images.
    
    Expects CSV with columns:
    - image_id or id_code: Image identifier
    - diagnosis or label: Class label (0-4 for APTOS)
    """
    
    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        transform: Optional[Callable] = None,
        image_col: str = "id_code",
        label_col: str = "diagnosis",
        image_extension: str = ".png",
        label_mapping: Optional[Dict[int, int]] = None
    ):
        """
        Args:
            csv_path: Path to CSV file with image IDs and labels
            image_dir: Directory containing images
            transform: Albumentations or torchvision transforms
            image_col: Column name for image IDs
            label_col: Column name for labels
            image_extension: File extension for images
            label_mapping: Dictionary to map original labels to task labels
                          e.g., {0:0, 1:1, 2:1, 3:1, 4:1} for binary
        """
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        self.image_col = image_col
        self.label_col = label_col
        self.image_extension = image_extension
        self.label_mapping = label_mapping
        
        # Apply label mapping if provided
        if label_mapping is not None:
            self.df[label_col] = self.df[label_col].map(label_mapping)
            # Remove rows with invalid labels after mapping
            self.df = self.df.dropna(subset=[label_col])
            self.df[label_col] = self.df[label_col].astype(int)
        
        print(f"Loaded dataset: {len(self.df)} samples")
        print(f"Class distribution:\n{self.df[label_col].value_counts().sort_index()}")
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Returns:
            image: Transformed image tensor
            label: Class label
        """
        row = self.df.iloc[idx]
        
        # Get image path
        image_id = row[self.image_col]
        image_path = os.path.join(self.image_dir, f"{image_id}{self.image_extension}")
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224), color='black')
        
        # Get label
        label = int(row[self.label_col])
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[int, int]:
        """Get distribution of classes in dataset."""
        return self.df[self.label_col].value_counts().to_dict()
    
    def compute_class_weights(self) -> torch.Tensor:
        """
        Compute inverse frequency class weights for imbalanced dataset.
        
        Returns:
            Tensor of class weights
        """
        class_counts = self.df[self.label_col].value_counts().sort_index()
        total_samples = len(self.df)
        n_classes = len(class_counts)
        
        # Inverse frequency weighting
        weights = total_samples / (n_classes * class_counts)
        
        return torch.tensor(weights.values, dtype=torch.float32)


def create_weighted_sampler(dataset: RetinopathyDataset) -> WeightedRandomSampler:
    """
    Create a WeightedRandomSampler to handle class imbalance.
    
    Args:
        dataset: RetinopathyDataset instance
        
    Returns:
        WeightedRandomSampler
    """
    # Get labels
    labels = dataset.df[dataset.label_col].values
    
    # Compute class weights
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    
    # Assign weight to each sample
    sample_weights = class_weights[labels]
    
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True
    )
    
    return sampler


def stratified_split(
    csv_path: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    label_col: str = "diagnosis",
    random_state: int = 42,
    output_dir: Optional[str] = None
) -> Tuple[str, str, str]:
    """
    Split dataset into train/val/test with stratification.
    
    Args:
        csv_path: Path to full dataset CSV
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        label_col: Column name for labels
        random_state: Random seed for reproducibility
        output_dir: Directory to save split CSVs (optional)
        
    Returns:
        Paths to train, val, test CSV files
    """
    df = pd.read_csv(csv_path)
    
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df, 
        test_size=test_ratio,
        stratify=df[label_col],
        random_state=random_state
    )
    
    # Second split: separate train and val
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_adjusted,
        stratify=train_val_df[label_col],
        random_state=random_state
    )
    
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples")
    print(f"Test: {len(test_df)} samples")
    
    # Save split CSVs if output_dir provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
        train_path = os.path.join(output_dir, "train.csv")
        val_path = os.path.join(output_dir, "val.csv")
        test_path = os.path.join(output_dir, "test.csv")
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        return train_path, val_path, test_path
    
    return train_df, val_df, test_df
