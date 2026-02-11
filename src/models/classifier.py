"""
Classification heads for Diabetic Retinopathy detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DRClassifier(nn.Module):
    """
    Classification head for Diabetic Retinopathy.
    
    Supports both multi-class (5 classes) and binary (2 classes) classification.
    """
    
    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.5,
        num_hidden_layers: int = 1,
        activation: str = "relu",
        use_batch_norm: bool = True
    ):
        """
        Args:
            feature_dim: Dimension of backbone features (e.g., 2048 for ResNet50)
            num_classes: Number of output classes (2 for binary, 5 for multi-class)
            hidden_dim: Dimension of hidden layers
            dropout: Dropout probability
            num_hidden_layers: Number of hidden FC layers (0 = linear classifier)
            activation: Activation function ('relu', 'leaky_relu', 'gelu')
            use_batch_norm: Use batch normalization
        """
        super(DRClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.num_hidden_layers = num_hidden_layers
        
        # Build classifier layers
        layers = []
        
        if num_hidden_layers == 0:
            # Simple linear classifier
            layers.append(nn.Linear(feature_dim, num_classes))
            
        else:
            # Multi-layer MLP
            in_dim = feature_dim
            
            for i in range(num_hidden_layers):
                # Linear layer
                layers.append(nn.Linear(in_dim, hidden_dim))
                
                # Batch norm
                if use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                
                # Activation
                if activation == "relu":
                    layers.append(nn.ReLU(inplace=True))
                elif activation == "leaky_relu":
                    layers.append(nn.LeakyReLU(0.1, inplace=True))
                elif activation == "gelu":
                    layers.append(nn.GELU())
                
                # Dropout
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                
                in_dim = hidden_dim
            
            # Final classification layer
            layers.append(nn.Linear(hidden_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Feature tensor from backbone [batch_size, feature_dim]
            
        Returns:
            Logits [batch_size, num_classes]
        """
        return self.classifier(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class probabilities.
        
        Args:
            x: Feature tensor
            
        Returns:
            Probabilities [batch_size, num_classes]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


class DRModel(nn.Module):
    """
    Complete model: Backbone + Classifier for Diabetic Retinopathy.
    """
    
    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.5,
        num_hidden_layers: int = 1
    ):
        """
        Args:
            backbone: Feature extractor backbone (e.g., ResNet50)
            num_classes: Number of output classes
            hidden_dim: Hidden layer dimension
            dropout: Dropout probability
            num_hidden_layers: Number of hidden layers
        """
        super(DRModel, self).__init__()
        
        self.backbone = backbone
        feature_dim = backbone.feature_dim
        
        self.classifier = DRClassifier(
            feature_dim=feature_dim,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_hidden_layers=num_hidden_layers
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through backbone and classifier.
        
        Args:
            x: Input images [batch_size, 3, H, W]
            
        Returns:
            Logits [batch_size, num_classes]
        """
        # Extract features
        features = self.backbone(x)
        
        # Handle different backbone output formats
        if features.dim() > 2:
            # Global average pooling if needed
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = features.view(features.size(0), -1)
        
        # Classify
        logits = self.classifier(features)
        
        return logits
    
    def predict(self, x: torch.Tensor) -> tuple:
        """
        Predict class and probabilities.
        
        Args:
            x: Input images
            
        Returns:
            predicted_classes: Predicted class indices
            probabilities: Class probabilities
        """
        logits = self.forward(x)
        probabilities = F.softmax(logits, dim=1)
        predicted_classes = torch.argmax(probabilities, dim=1)
        
        return predicted_classes, probabilities
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from backbone (for visualization or transfer learning).
        
        Args:
            x: Input images
            
        Returns:
            Feature tensor
        """
        return self.backbone(x)
