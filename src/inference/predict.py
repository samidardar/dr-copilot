"""
Inference script for Diabetic Retinopathy detection.

Usage:
    python -m src.inference.predict --image_path path/to/image.jpg --config configs/xxx.yaml --checkpoint path/to/model.pth

Or from Python:
    from src.inference.predict import Predictor
    predictor = Predictor(config_path, checkpoint_path)
    result = predictor.predict("image.jpg")
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.transforms import get_val_transforms
from src.models.backbone import get_backbone, get_last_conv_layer
from src.models.classifier import DRModel
from src.utils.config import load_config


class Predictor:
    """
    Predictor class for Diabetic Retinopathy detection.
    """
    
    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda"):
        """
        Initialize predictor.
        
        Args:
            config_path: Path to config YAML file
            checkpoint_path: Path to model checkpoint (.pth)
            device: Device to run inference on ("cuda" or "cpu")
        """
        self.config = load_config(config_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        print(f"🔧 Initialisation Predictor")
        print(f"   Device: {self.device}")
        print(f"   Config: {config_path}")
        print(f"   Checkpoint: {checkpoint_path}")
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Load transforms
        self.transform = get_val_transforms(
            image_size=self.config.data.image_size,
            mean=self.config.data.normalize.mean,
            std=self.config.data.normalize.std,
        )
        
        # Class names
        self.class_names = self.config.task.class_names
        
        print(f"   Classes: {self.class_names}")
        print(f"   ✓ Prêt pour l'inférence\n")
    
    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """Load model from checkpoint."""
        # Create model
        backbone = get_backbone(
            backbone_name=self.config.model.backbone,
            pretrained=False,  # No need for pretrained during inference
        )
        
        model = DRModel(
            backbone=backbone,
            num_classes=self.config.task.num_classes,
            hidden_dim=self.config.model.classifier.hidden_dim,
            dropout=self.config.model.classifier.dropout,
            num_hidden_layers=self.config.model.classifier.num_hidden_layers,
        )
        
        # Load weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        
        return model
    
    def predict(self, image_path: str, return_gradcam: bool = True) -> dict:
        """
        Predict on a single image.
        
        Args:
            image_path: Path to input image
            return_gradcam: Whether to compute and return Grad-CAM
            
        Returns:
            Dictionary with prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        
        # Apply transforms
        transformed = self.transform(image=image_np)
        image_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = F.softmax(logits, dim=1)
        
        # Get prediction
        probs = probabilities[0].cpu().numpy()
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        result = {
            'image_path': image_path,
            'predicted_class': predicted_class,
            'predicted_label': self.class_names[predicted_class],
            'confidence': confidence,
            'probabilities': {
                name: float(prob) 
                for name, prob in zip(self.class_names, probs)
            },
        }
        
        # Grad-CAM
        if return_gradcam and self.config.inference.gradcam.enabled:
            gradcam = self._compute_gradcam(image_tensor, predicted_class)
            result['gradcam'] = gradcam
        
        return result
    
    def _compute_gradcam(self, image_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """
        Compute Grad-CAM heatmap.
        
        Args:
            image_tensor: Preprocessed image tensor
            target_class: Class to visualize
            
        Returns:
            Grad-CAM heatmap as numpy array
        """
        # Get target layer
        target_layer = get_last_conv_layer(
            self.model.backbone, 
            self.config.model.backbone
        )
        
        # Forward pass with gradient tracking
        self.model.zero_grad()
        
        # Hook to capture gradients and activations
        gradients = []
        activations = []
        
        def forward_hook(module, input, output):
            activations.append(output)
        
        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])
        
        # Register hooks
        handle_forward = target_layer.register_forward_hook(forward_hook)
        handle_backward = target_layer.register_full_backward_hook(backward_hook)
        
        # Forward pass
        logits = self.model(image_tensor)
        
        # Backward pass for target class
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)
        
        # Remove hooks
        handle_forward.remove()
        handle_backward.remove()
        
        # Compute Grad-CAM
        grads = gradients[0].cpu().data.numpy()[0]  # [C, H, W]
        acts = activations[0].cpu().data.numpy()[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = np.mean(grads, axis=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]
        
        # ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        
        # Resize to image size
        cam = cv2.resize(cam, (image_tensor.shape[3], image_tensor.shape[2]))
        
        return cam
    
    def visualize_prediction(
        self, 
        image_path: str, 
        result: dict, 
        save_path: str = None,
        alpha: float = 0.5
    ):
        """
        Visualize prediction with Grad-CAM overlay.
        
        Args:
            image_path: Path to original image
            result: Prediction result from predict()
            save_path: Path to save visualization (optional)
            alpha: Transparency of heatmap overlay
        """
        # Load original image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Grad-CAM
        if 'gradcam' in result:
            cam = result['gradcam']
            axes[1].imshow(cam, cmap='jet')
            axes[1].set_title('Grad-CAM Heatmap')
            axes[1].axis('off')
            
            # Overlay
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(image_np, 1 - alpha, heatmap, alpha, 0)
            
            axes[2].imshow(overlay)
            axes[2].set_title(f'Overlay\n{result["predicted_label"]} ({result["confidence"]:.1%})')
            axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Visualisation sauvegardée: {save_path}")
        else:
            plt.show()
        
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Inference for Diabetic Retinopathy Detection"
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to input image"
    )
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
        help="Path to model checkpoint (.pth)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="predictions",
        help="Directory to save outputs"
    )
    parser.add_argument(
        "--no_gradcam",
        action="store_true",
        help="Disable Grad-CAM computation"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize predictor
    predictor = Predictor(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    # Predict
    print(f"🔍 Analyse: {args.image_path}")
    result = predictor.predict(
        image_path=args.image_path,
        return_gradcam=not args.no_gradcam
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("📊 RÉSULTATS")
    print("=" * 60)
    print(f"Image: {result['image_path']}")
    print(f"Classe prédite: {result['predicted_label']}")
    print(f"Confiance: {result['confidence']:.2%}")
    print("\nProbabilités:")
    for name, prob in result['probabilities'].items():
        print(f"   {name}: {prob:.2%}")
    print("=" * 60)
    
    # Visualize
    basename = os.path.splitext(os.path.basename(args.image_path))[0]
    vis_path = os.path.join(args.output_dir, f"{basename}_prediction.png")
    
    predictor.visualize_prediction(
        image_path=args.image_path,
        result=result,
        save_path=vis_path
    )
    
    print(f"\n✅ Prédiction terminée!")
    print(f"   Visualisation: {vis_path}")


if __name__ == "__main__":
    main()
