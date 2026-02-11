"""
Evaluation script for Diabetic Retinopathy detection.

Computes comprehensive metrics and generates visualizations.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from data.dataset import RetinopathyDataset
from data.transforms import get_val_transforms
from models.backbone import get_backbone
from models.classifier import DRModel
from training.metrics import MetricsTracker, compute_metrics, analyze_false_negatives
from utils.config import load_config
from utils.logging_utils import setup_logger


def evaluate(config_path: str, checkpoint_path: str, output_dir: str):
    """
    Evaluate model on test set.
    
    Args:
        config_path: Path to configuration file
        checkpoint_path: Path to model checkpoint
        output_dir: Directory to save evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Setup logger
    logger = setup_logger('dr_evaluation', log_file=os.path.join(output_dir, 'eval.log'))
    
    # Load config
    config = load_config(config_path)
    logger.info(f"Loaded config from: {config_path}")
    
    # Device
    device = torch.device(config.project.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load test dataset
    test_csv = os.path.join(
        os.path.dirname(config.data.train_csv),
        'splits',
        'test.csv'
    )
    
    if not os.path.exists(test_csv):
        logger.error(f"Test CSV not found: {test_csv}")
        logger.error("Please run training first to create train/val/test splits")
        return
    
    val_transform = get_val_transforms(
        image_size=config.data.image_size,
        mean=config.data.normalize.mean,
        std=config.data.normalize.std,
    )
    
    test_dataset = RetinopathyDataset(
        csv_path=test_csv,
        image_dir=config.data.image_dir,
        transform=val_transform,
        image_col=config.data.image_col,
        label_col=config.data.label_col,
        label_mapping=config.task.label_mapping,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.evaluation.batch_size,
        shuffle=False,
        num_workers=config.evaluation.num_workers,
        pin_memory=True,
    )
    
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Create model
    backbone = get_backbone(
        backbone_name=config.model.backbone,
        pretrained=False,  # Don't need pretrained for inference
    )
    
    model = DRModel(
        backbone=backbone,
        num_classes=config.task.num_classes,
        hidden_dim=config.model.classifier.hidden_dim,
        dropout=config.model.classifier.dropout,
        num_hidden_layers=config.model.classifier.num_hidden_layers,
    )
    
    # Load checkpoint
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    logger.info(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Evaluate
    logger.info("Evaluating on test set...")
    
    metrics_tracker = MetricsTracker(num_classes=config.task.num_classes)
    all_probs = []
    all_labels = []
    all_preds = []
    all_image_ids = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            # Store
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            
            # Update metrics
            metrics_tracker.update(logits, labels)
    
    # Concatenate all batches
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)
    
    # Compute metrics
    metrics = metrics_tracker.compute()
    
    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall (Sensitivity): {metrics['recall']:.4f}")
    if 'specificity' in metrics:
        logger.info(f"Specificity: {metrics['specificity']:.4f}")
    logger.info(f"F1 Score: {metrics['f1']:.4f}")
    logger.info(f"AUC-ROC: {metrics.get('auc_roc', 0):.4f}")
    logger.info("=" * 50)
    
    # Save metrics to JSON
    metrics_dict = {k: float(v) for k, v in metrics.items()}
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    
    # Plot confusion matrix
    if config.evaluation.metrics and 'confusion_matrix' in config.evaluation.metrics:
        cm = metrics_tracker.get_confusion_matrix()
        plot_confusion_matrix(
            cm,
            class_names=config.task.class_names,
            save_path=os.path.join(output_dir, 'confusion_matrix.png')
        )
        logger.info(f"Saved confusion matrix to {output_dir}/confusion_matrix.png")
    
    # Plot ROC curve
    if config.task.num_classes == 2 and config.evaluation.metrics and 'auc_roc' in config.evaluation.metrics:
        plot_roc_curve(
            all_labels,
            all_probs[:, 1],  # Probability of positive class
            save_path=os.path.join(output_dir, 'roc_curve.png')
        )
        logger.info(f"Saved ROC curve to {output_dir}/roc_curve.png")
    
    # Analyze false negatives
    if config.task.num_classes == 2 and config.evaluation.analyze_false_negatives:
        fn_analysis = analyze_false_negatives(all_labels, all_preds)
        logger.info(f"\nFalse Negative Analysis:")
        logger.info(f"Total false negatives: {fn_analysis['total_false_negatives']}")
        logger.info(f"False negative rate: {fn_analysis['false_negative_rate']:.4f}")
        
        # Save false negatives report
        with open(os.path.join(output_dir, 'false_negatives.json'), 'w') as f:
            json.dump(fn_analysis, f, indent=2)
    
    # Save predictions if requested
    if config.evaluation.save_predictions:
        predictions_df = {
            'true_label': all_labels.tolist(),
            'predicted_label': all_preds.tolist(),
        }
        # Add probabilities for each class
        for i in range(config.task.num_classes):
            predictions_df[f'prob_class_{i}'] = all_probs[:, i].tolist()
        
        import pandas as pd
        df = pd.DataFrame(predictions_df)
        df.to_csv(os.path.join(output_dir, 'predictions.csv'), index=False)
        logger.info(f"Saved predictions to {output_dir}/predictions.csv")
    
    logger.info(f"\nEvaluation complete! Results saved to: {output_dir}")


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(10, 8))
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Proportion'}
    )
    
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    
    plt.plot(
        fpr, tpr,
        color='darkorange',
        lw=2,
        label=f'ROC curve (AUC = {roc_auc:.3f})'
    )
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Diabetic Retinopathy Model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results"
    )
    
    args = parser.parse_args()
    
    evaluate(args.config, args.checkpoint, args.output_dir)
