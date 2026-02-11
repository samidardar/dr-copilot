"""
Model backbones for Diabetic Retinopathy detection.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import List, Optional


def get_backbone(
    backbone_name: str = "resnet50",
    pretrained: bool = True,
    freeze_layers: bool = False,
    freeze_until_layer: Optional[int] = None
) -> nn.Module:
    """
    Load a pretrained backbone for feature extraction.
    
    Args:
        backbone_name: Model architecture ('resnet50', 'efficientnet_b0', 'efficientnet_b3')
        pretrained: Use ImageNet pretrained weights
        freeze_layers: Freeze all backbone layers
        freeze_until_layer: Freeze layers up to this index (for partial fine-tuning)
        
    Returns:
        Backbone model
    """
    if backbone_name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        # Remove the final FC layer
        backbone.fc = nn.Identity()
        feature_dim = 2048
        
    elif backbone_name == "resnet101":
        weights = models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet101(weights=weights)
        backbone.fc = nn.Identity()
        feature_dim = 2048
        
    elif backbone_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        # Remove classifier
        backbone.classifier = nn.Identity()
        feature_dim = 1280
        
    elif backbone_name == "efficientnet_b3":
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)
        backbone.classifier = nn.Identity()
        feature_dim = 1536
        
    elif backbone_name == "efficientnet_b4":
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights)
        backbone.classifier = nn.Identity()
        feature_dim = 1792
        
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")
    
    # Freeze layers if requested
    if freeze_layers:
        for param in backbone.parameters():
            param.requires_grad = False
        print(f"All {backbone_name} layers frozen")
    
    elif freeze_until_layer is not None:
        # Freeze early layers, train later layers
        children = list(backbone.children())
        for i, child in enumerate(children):
            if i < freeze_until_layer:
                for param in child.parameters():
                    param.requires_grad = False
        print(f"Frozen first {freeze_until_layer} layers of {backbone_name}")
    
    # Store feature dimension as attribute
    backbone.feature_dim = feature_dim
    
    return backbone


def unfreeze_layers(backbone: nn.Module, layer_names: Optional[List[str]] = None):
    """
    Unfreeze specific layers or all layers for fine-tuning.
    
    Args:
        backbone: Backbone model
        layer_names: List of layer names to unfreeze (None = unfreeze all)
    """
    if layer_names is None:
        # Unfreeze all
        for param in backbone.parameters():
            param.requires_grad = True
        print("All backbone layers unfrozen")
    else:
        # Unfreeze specific layers
        for name, param in backbone.named_parameters():
            if any(layer_name in name for layer_name in layer_names):
                param.requires_grad = True
        print(f"Unfrozen layers: {layer_names}")


def get_last_conv_layer(backbone: nn.Module, backbone_name: str) -> nn.Module:
    """
    Get the last convolutional layer for Grad-CAM visualization.
    
    Args:
        backbone: Backbone model
        backbone_name: Name of backbone architecture
        
    Returns:
        Last convolutional layer
    """
    if "resnet" in backbone_name.lower():
        # For ResNet, use layer4
        return backbone.layer4
    elif "efficientnet" in backbone_name.lower():
        # For EfficientNet, use features block
        return backbone.features
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")
