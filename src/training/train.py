"""
Training script for Diabetic Retinopathy detection.

Focus on clinical metrics: sensitivity (recall) and AUC-ROC.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.dataset import RetinopathyDataset, create_weighted_sampler, stratified_split
from data.transforms import get_train_transforms, get_val_transforms
from models.backbone import get_backbone
from models.classifier import DRModel
from models.losses import get_loss_function, compute_class_weights
from training.metrics import MetricsTracker, compute_metrics
from utils.config import load_config, save_config
from utils.logging_utils import setup_logger, create_experiment_dir


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
    logger
) -> dict:
    """Train for one epoch."""
    model.train()
    metrics_tracker = MetricsTracker(num_classes=model.classifier.num_classes)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Update metrics
        metrics_tracker.update(logits, labels, loss.item())
        
        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    metrics = metrics_tracker.compute()
    logger.info(f"Train Epoch {epoch}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, Recall={metrics['recall']:.4f}")
    
    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
    epoch: int,
    logger
) -> dict:
    """Validate the model."""
    model.eval()
    metrics_tracker = MetricsTracker(num_classes=model.classifier.num_classes)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)
        
        # Update metrics
        metrics_tracker.update(logits, labels, loss.item())
    
    metrics = metrics_tracker.compute()
    logger.info(f"Val Epoch {epoch}: Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, Recall={metrics['recall']:.4f}, AUC={metrics.get('auc_roc', 0):.4f}")
    
    return metrics


def train(config_path: str):
    """
    Main training function.
    
    Args:
        config_path: Path to YAML configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Set seed for reproducibility
    set_seed(config.project.seed)
    
    # Create experiment directory
    exp_dir = create_experiment_dir(
        config.output.base_dir,
        config.task.name
    )
    
    # Setup logger
    logger = setup_logger(
        'dr_training',
        log_file=os.path.join(exp_dir, 'logs', 'training.log')
    )
    logger.info(f"Starting training for task: {config.task.name}")
    logger.info(f"Experiment directory: {exp_dir}")
    
    # Save config
    save_config(config, os.path.join(exp_dir, 'config.yaml'))
    
    # Device
    device = torch.device(config.project.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Data transforms
    train_transform = get_train_transforms(
        image_size=config.data.image_size,
        mean=config.data.normalize.mean,
        std=config.data.normalize.std,
        horizontal_flip_prob=config.data.augmentation.horizontal_flip_prob,
        vertical_flip_prob=config.data.augmentation.vertical_flip_prob,
        rotation_degrees=config.data.augmentation.rotation_degrees,
        brightness_limit=config.data.augmentation.brightness_limit,
        contrast_limit=config.data.augmentation.contrast_limit,
    )
    
    val_transform = get_val_transforms(
        image_size=config.data.image_size,
        mean=config.data.normalize.mean,
        std=config.data.normalize.std,
    )
    
    # Check if splits exist, otherwise create them
    split_dir = os.path.join(os.path.dirname(config.data.train_csv), 'splits')
    train_csv = os.path.join(split_dir, 'train.csv')
    val_csv = os.path.join(split_dir, 'val.csv')
    test_csv = os.path.join(split_dir, 'test.csv')
    
    if not os.path.exists(train_csv):
        logger.info("Creating train/val/test splits...")
        os.makedirs(split_dir, exist_ok=True)
        stratified_split(
            config.data.train_csv,
            train_ratio=config.data.split.train_ratio,
            val_ratio=config.data.split.val_ratio,
            test_ratio=config.data.split.test_ratio,
            label_col=config.data.label_col,
            random_state=config.project.seed,
            output_dir=split_dir
        )
    
    # Create datasets
    logger.info("Loading datasets...")
    train_dataset = RetinopathyDataset(
        csv_path=train_csv,
        image_dir=config.data.image_dir,
        transform=train_transform,
        image_col=config.data.image_col,
        label_col=config.data.label_col,
        label_mapping=config.task.label_mapping,
    )
    
    val_dataset = RetinopathyDataset(
        csv_path=val_csv,
        image_dir=config.data.image_dir,
        transform=val_transform,
        image_col=config.data.image_col,
        label_col=config.data.label_col,
        label_mapping=config.task.label_mapping,
    )
    
    # Compute class weights for imbalanced dataset
    class_weights = None
    sampler = None
    
    if config.data.class_balancing.method == "weighted_loss":
        logger.info("Using weighted cross-entropy loss")
        class_weights = train_dataset.compute_class_weights()
        class_weights = class_weights.to(device)
        
    elif config.data.class_balancing.method == "focal":
        logger.info("Using focal loss")
        class_weights = train_dataset.compute_class_weights()
        class_weights = class_weights.to(device)
        
    elif config.data.class_balancing.method == "weighted_sampler":
        logger.info("Using weighted random sampler")
        sampler = create_weighted_sampler(train_dataset)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        sampler=sampler,  # None if not using weighted sampler
        shuffle=(sampler is None),  # Only shuffle if not using sampler
        num_workers=config.training.num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=True,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    logger.info("Creating model...")
    backbone = get_backbone(
        backbone_name=config.model.backbone,
        pretrained=config.model.pretrained,
        freeze_layers=config.model.freeze_backbone,
        freeze_until_layer=config.model.freeze_until_layer,
    )
    
    model = DRModel(
        backbone=backbone,
        num_classes=config.task.num_classes,
        hidden_dim=config.model.classifier.hidden_dim,
        dropout=config.model.classifier.dropout,
        num_hidden_layers=config.model.classifier.num_hidden_layers,
    )
    model = model.to(device)
    
    logger.info(f"Model: {config.model.backbone}, Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # Loss function
    if config.data.class_balancing.method == "focal":
        criterion = get_loss_function(
            "focal",
            num_classes=config.task.num_classes,
            class_weights=class_weights,
            focal_gamma=config.data.class_balancing.focal_loss.gamma,
            device=device,
        )
    elif config.data.class_balancing.method == "weighted_loss":
        criterion = get_loss_function(
            "weighted_cross_entropy",
            num_classes=config.task.num_classes,
            class_weights=class_weights,
            device=device,
        )
    else:
        criterion = get_loss_function(
            "cross_entropy",
            num_classes=config.task.num_classes,
            device=device,
        )
    
    # Optimizer
    if config.training.optimizer.name == "Adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.optimizer.lr,
            weight_decay=config.training.optimizer.weight_decay,
        )
    elif config.training.optimizer.name == "AdamW":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.optimizer.lr,
            weight_decay=config.training.optimizer.weight_decay,
        )
    elif config.training.optimizer.name == "SGD":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training.optimizer.lr,
            momentum=0.9,
            weight_decay=config.training.optimizer.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer.name}")
    
    # Learning rate scheduler
    if config.training.scheduler.name == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.training.scheduler.T_max,
            eta_min=config.training.scheduler.eta_min,
        )
    elif config.training.scheduler.name == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.training.scheduler.step_size,
            gamma=config.training.scheduler.gamma,
        )
    elif config.training.scheduler.name == "ReduceLROnPlateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max' if config.training.early_stopping.mode == 'max' else 'min',
            patience=5,
            factor=0.5,
        )
    else:
        scheduler = None
    
    # Early stopping setup
    best_metric = 0.0 if config.training.early_stopping.mode == 'max' else float('inf')
    patience_counter = 0
    
    # Training loop
    logger.info("Starting training loop...")
    for epoch in range(1, config.training.num_epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, logger)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, epoch, logger)
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics[config.training.early_stopping.monitor])
            else:
                scheduler.step()
        
        # Check if best model (focus on recall/sensitivity)
        current_metric = val_metrics[config.training.early_stopping.monitor]
        is_better = (
            current_metric > best_metric 
            if config.training.early_stopping.mode == 'max' 
            else current_metric < best_metric
        )
        
        if is_better:
            improvement = abs(current_metric - best_metric)
            if improvement > config.training.early_stopping.min_delta:
                best_metric = current_metric
                patience_counter = 0
                
                # Save best model
                if config.training.checkpoint.save_best:
                    checkpoint_path = os.path.join(exp_dir, 'checkpoints', 'best_model.pth')
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_metric': best_metric,
                        'config': config.to_dict(),
                    }, checkpoint_path)
                    logger.info(f"Saved best model (epoch {epoch}, {config.training.early_stopping.monitor}={best_metric:.4f})")
        else:
            patience_counter += 1
            logger.info(f"No improvement for {patience_counter} epochs")
        
        # Early stopping
        if config.training.early_stopping.enabled and patience_counter >= config.training.early_stopping.patience:
            logger.info(f"Early stopping triggered after {epoch} epochs")
            break
    
    # Save last model
    if config.training.checkpoint.save_last:
        checkpoint_path = os.path.join(exp_dir, 'checkpoints', 'last_model.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config.to_dict(),
        }, checkpoint_path)
        logger.info(f"Saved last model (epoch {epoch})")
    
    logger.info(f"Training completed! Best {config.training.early_stopping.monitor}: {best_metric:.4f}")
    logger.info(f"Experiment directory: {exp_dir}")
    
    return exp_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Diabetic Retinopathy Detection Model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration YAML file"
    )
    
    args = parser.parse_args()
    
    train(args.config)
