"""
Loss functions for handling class imbalance in Diabetic Retinopathy detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focuses learning on hard examples and down-weights easy negatives.
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """
    
    def __init__(
        self,
        num_classes: int,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean"
    ):
        """
        Args:
            num_classes: Number of classes
            gamma: Focusing parameter (higher = more focus on hard examples)
            alpha: Class weight tensor [num_classes] or None for equal weighting
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        
        if alpha is not None:
            self.register_buffer('alpha', alpha)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Model logits [batch_size, num_classes]
            targets: Ground truth class indices [batch_size]
            
        Returns:
            Focal loss value
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        
        # Get probabilities
        pt = torch.exp(-ce_loss)
        
        # Apply focal weighting
        focal_weight = (1 - pt) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    
    Prevents overconfidence and improves generalization.
    """
    
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        """
        Args:
            num_classes: Number of classes
            smoothing: Smoothing factor (0 = no smoothing)
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing cross-entropy.
        
        Args:
            inputs: Model logits [batch_size, num_classes]
            targets: Ground truth class indices [batch_size]
            
        Returns:
            Loss value
        """
        # Convert targets to one-hot
        targets_one_hot = F.one_hot(targets, self.num_classes).float()
        
        # Apply smoothing
        targets_smooth = targets_one_hot * self.confidence + self.smoothing / self.num_classes
        
        # Compute cross-entropy
        log_probs = F.log_softmax(inputs, dim=1)
        loss = -(targets_smooth * log_probs).sum(dim=1).mean()
        
        return loss


def get_loss_function(
    loss_name: str,
    num_classes: int,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    device: str = "cuda"
) -> nn.Module:
    """
    Factory function to get appropriate loss function.
    
    Args:
        loss_name: 'cross_entropy', 'weighted_cross_entropy', 'focal', 'label_smoothing'
        num_classes: Number of classes
        class_weights: Tensor of class weights [num_classes]
        focal_gamma: Gamma parameter for focal loss
        device: Device to place loss function
        
    Returns:
        Loss function module
    """
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()
    
    elif loss_name == "weighted_cross_entropy":
        if class_weights is None:
            raise ValueError("class_weights required for weighted_cross_entropy")
        return nn.CrossEntropyLoss(weight=class_weights.to(device))
    
    elif loss_name == "focal":
        alpha = class_weights.to(device) if class_weights is not None else None
        return FocalLoss(num_classes=num_classes, gamma=focal_gamma, alpha=alpha)
    
    elif loss_name == "label_smoothing":
        return LabelSmoothingCrossEntropy(num_classes=num_classes, smoothing=0.1)
    
    elif loss_name == "weighted_focal":
        if class_weights is None:
            raise ValueError("class_weights required for weighted_focal")
        return FocalLoss(
            num_classes=num_classes,
            gamma=focal_gamma,
            alpha=class_weights.to(device)
        )
    
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")


def compute_class_weights(class_counts: torch.Tensor, mode: str = "inverse") -> torch.Tensor:
    """
    Compute class weights for imbalanced datasets.
    
    Args:
        class_counts: Tensor of sample counts per class
        mode: Weighting mode ('inverse', 'inverse_sqrt', 'effective')
        
    Returns:
        Tensor of class weights
    """
    if mode == "inverse":
        # Inverse frequency weighting
        weights = 1.0 / class_counts.float()
        
    elif mode == "inverse_sqrt":
        # Inverse square root weighting (smoother)
        weights = 1.0 / torch.sqrt(class_counts.float())
        
    elif mode == "effective":
        # Effective number of samples
        beta = 0.9999
        effective_num = 1.0 - torch.pow(beta, class_counts.float())
        weights = (1.0 - beta) / effective_num
        
    else:
        raise ValueError(f"Unknown weight mode: {mode}")
    
    # Normalize weights
    weights = weights / weights.sum() * len(weights)
    
    return weights
