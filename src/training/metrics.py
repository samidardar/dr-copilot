"""
Metrics computation for Diabetic Retinopathy detection.

Focus on clinical metrics: sensitivity (recall), specificity, AUC-ROC.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple, Optional
import warnings


class MetricsTracker:
    """
    Track and compute metrics during training and evaluation.
    """
    
    def __init__(self, num_classes: int, task_type: str = "binary"):
        """
        Args:
            num_classes: Number of classes
            task_type: 'binary' or 'multiclass'
        """
        self.num_classes = num_classes
        self.task_type = task_type
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.all_preds = []
        self.all_probs = []
        self.all_labels = []
        self.total_loss = 0.0
        self.num_batches = 0
    
    def update(self, logits: torch.Tensor, labels: torch.Tensor, loss: float = 0.0):
        """
        Update metrics with a batch of predictions.
        
        Args:
            logits: Model outputs [batch_size, num_classes]
            labels: Ground truth labels [batch_size]
            loss: Batch loss value
        """
        # Get predictions
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        
        # Store
        self.all_preds.extend(preds.cpu().numpy())
        self.all_probs.extend(probs.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())
        self.total_loss += loss
        self.num_batches += 1
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Returns:
            Dictionary of metric values
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_preds)
        y_prob = np.array(self.all_probs)
        
        metrics = {
            'loss': self.total_loss / max(self.num_batches, 1),
            'accuracy': accuracy_score(y_true, y_pred),
        }
        
        # Binary classification metrics
        if self.num_classes == 2:
            # For binary, positive class (DR present) is class 1
            metrics['precision'] = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            metrics['sensitivity'] = metrics['recall']  # Same as recall for positive class
            metrics['specificity'] = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
            
            # AUC-ROC (probability of positive class)
            try:
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob[:, 1])
            except ValueError:
                metrics['auc_roc'] = 0.5  # Default if only one class present
        
        # Multi-class metrics
        else:
            average = 'macro'  # Macro-averaged for multi-class
            metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average=average, zero_division=0)
            
            # Per-class recall (sensitivity for each class)
            per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
            for i, recall in enumerate(per_class_recall):
                metrics[f'recall_class_{i}'] = recall
            
            # Multi-class AUC-ROC (One-vs-Rest)
            try:
                metrics['auc_roc'] = roc_auc_score(
                    y_true, y_prob, multi_class='ovr', average='macro'
                )
            except ValueError:
                metrics['auc_roc'] = 0.5
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(self.all_labels, self.all_preds)
    
    def get_classification_report(self) -> str:
        """Get detailed classification report."""
        return classification_report(
            self.all_labels,
            self.all_preds,
            target_names=[f'Class {i}' for i in range(self.num_classes)]
        )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 2,
    pos_label: int = 1
) -> Dict[str, float]:
    """
    Compute comprehensive metrics for evaluation.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for AUC)
        num_classes: Number of classes
        pos_label: Positive class label (for binary classification)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, pos_label=pos_label, average='binary' if num_classes == 2 else 'macro', zero_division=0),
        'recall': recall_score(y_true, y_pred, pos_label=pos_label, average='binary' if num_classes == 2 else 'macro', zero_division=0),
        'f1': f1_score(y_true, y_pred, pos_label=pos_label, average='binary' if num_classes == 2 else 'macro', zero_division=0),
    }
    
    # Add sensitivity and specificity for binary case
    if num_classes == 2:
        metrics['sensitivity'] = metrics['recall']
        metrics['specificity'] = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    
    # AUC-ROC
    if y_prob is not None:
        try:
            if num_classes == 2:
                # Binary: use probability of positive class
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob[:, pos_label])
            else:
                # Multi-class
                metrics['auc_roc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
        except ValueError as e:
            warnings.warn(f"Could not compute AUC: {e}")
            metrics['auc_roc'] = 0.0
    
    return metrics


def compute_sensitivity_at_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specificity_threshold: float = 0.95
) -> float:
    """
    Compute sensitivity at a given specificity threshold.
    
    Clinically relevant: "What is the detection rate if we allow 5% false positives?"
    
    Args:
        y_true: Ground truth labels
        y_prob: Predicted probabilities for positive class
        specificity_threshold: Target specificity (e.g., 0.95 for 95%)
        
    Returns:
        Sensitivity at the specified specificity
    """
    from sklearn.metrics import roc_curve
    
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    # Find the operating point where specificity >= threshold
    # specificity = 1 - fpr
    target_fpr = 1 - specificity_threshold
    
    # Find index where fpr is closest to target
    idx = np.argmin(np.abs(fpr - target_fpr))
    
    return tpr[idx]


def analyze_false_negatives(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    image_ids: Optional[np.ndarray] = None
) -> Dict:
    """
    Analyze false negative cases (missed DR cases).
    
    Critical for medical applications - we need to understand why we missed positive cases.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        image_ids: Image identifiers (optional)
        
    Returns:
        Dictionary with false negative analysis
    """
    # Find false negatives (true positive, predicted negative)
    fn_mask = (y_true == 1) & (y_pred == 0)
    fn_indices = np.where(fn_mask)[0]
    
    analysis = {
        'total_false_negatives': len(fn_indices),
        'false_negative_rate': len(fn_indices) / max(np.sum(y_true == 1), 1),
        'indices': fn_indices.tolist(),
    }
    
    if image_ids is not None:
        analysis['image_ids'] = image_ids[fn_indices].tolist()
    
    return analysis
