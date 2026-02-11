"""
Hyperparameter Grid Search for Diabetic Retinopathy Detection.
Optimisé pour GTX 1650 - trouve les meilleurs hyperparamètres.

Usage: python hyperparameter_search.py
"""

import os
import sys
import json
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))

from src.data.dataset import RetinopathyDataset, create_weighted_sampler
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.backbone import get_backbone
from src.models.classifier import DRModel
from src.models.losses import get_loss_function, FocalLoss
from src.training.metrics import MetricsTracker
from src.utils.config import load_config

# 🎯 GRILLE DE RECHERCHE (modifie ces valeurs si besoin)
PARAM_GRID = {
    'learning_rate': [1e-4, 5e-5, 1e-5],
    'batch_size': [4, 8],  # GTX 1650: max 8
    'dropout': [0.3, 0.5, 0.7],
    'focal_gamma': [1.0, 2.0, 3.0],
    'hidden_dim': [128, 256, 512],
    'backbone': ['efficientnet_b0', 'resnet50'],  # efficientnet_b0 = plus rapide
}

# ⚙️ PARAMÈTRES FIXES
FIXED_PARAMS = {
    'num_epochs': 30,  # Court pour grid search
    'patience': 10,
    'image_size': 224,
    'num_classes': 2,
}


def train_with_params(params, config, train_loader, val_loader, device):
    """
    Train model with specific hyperparameters.
    Returns best validation recall.
    """
    # Create model
    backbone = get_backbone(
        backbone_name=params['backbone'],
        pretrained=True,
    )
    
    model = DRModel(
        backbone=backbone,
        num_classes=2,
        hidden_dim=params['hidden_dim'],
        dropout=params['dropout'],
        num_hidden_layers=1,
    )
    model = model.to(device)
    
    # Loss function (Focal Loss)
    criterion = FocalLoss(
        num_classes=2,
        gamma=params['focal_gamma'],
    )
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=params['learning_rate'],
        weight_decay=0.01,
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=FIXED_PARAMS['num_epochs'],
        eta_min=1e-6,
    )
    
    best_recall = 0.0
    patience_counter = 0
    
    for epoch in range(FIXED_PARAMS['num_epochs']):
        # Training
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        
        scheduler.step()
        
        # Validation
        model.eval()
        metrics_tracker = MetricsTracker(num_classes=2)
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                metrics_tracker.update(logits, labels)
        
        metrics = metrics_tracker.compute()
        val_recall = metrics['recall']
        
        # Early stopping check
        if val_recall > best_recall + 0.001:
            best_recall = val_recall
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= FIXED_PARAMS['patience']:
            break
    
    return best_recall


def grid_search():
    """
    Perform grid search over hyperparameters.
    """
    print("=" * 70)
    print("🔬 GRID SEARCH - Hyperparameter Tuning")
    print("=" * 70)
    print(f"\n📊 Configuration:")
    print(f"   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"   Epochs par essai: {FIXED_PARAMS['num_epochs']}")
    print(f"   Total combinaisons: {np.prod([len(v) for v in PARAM_GRID.values()])}")
    print()
    
    # Load base config
    config = load_config("configs/gtx1650_optimized.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Prepare data
    print("📁 Chargement des données...")
    
    transform_train = get_train_transforms(image_size=224)
    transform_val = get_val_transforms(image_size=224)
    
    train_dataset = RetinopathyDataset(
        csv_path="data/aptos2019/splits/train.csv",
        image_dir="data/aptos2019/train_images",
        transform=transform_train,
        label_mapping={0:0, 1:1, 2:1, 3:1, 4:1},
    )
    
    val_dataset = RetinopathyDataset(
        csv_path="data/aptos2019/splits/val.csv",
        image_dir="data/aptos2019/train_images",
        transform=transform_val,
        label_mapping={0:0, 1:1, 2:1, 3:1, 4:1},
    )
    
    print(f"   Train: {len(train_dataset)} images")
    print(f"   Val: {len(val_dataset)} images\n")
    
    # Generate all combinations
    keys = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    combinations = list(itertools.product(*values))
    
    results = []
    
    print("🚀 Démarrage du Grid Search...")
    print("=" * 70)
    
    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        
        print(f"\n📌 Essai {i+1}/{len(combinations)}")
        print(f"   Params: {params}")
        
        # Create data loaders with current batch size
        train_loader = DataLoader(
            train_dataset,
            batch_size=params['batch_size'],
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=params['batch_size'] * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )
        
        # Train
        try:
            best_recall = train_with_params(params, config, train_loader, val_loader, device)
            
            result = {
                **params,
                'val_recall': best_recall,
                'status': 'success',
            }
            results.append(result)
            
            print(f"   ✅ Meilleur Recall: {best_recall:.4f}")
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"   ❌ Out of memory (batch_size={params['batch_size']} trop grand)")
                results.append({**params, 'val_recall': 0.0, 'status': 'oom'})
            else:
                raise e
        
        # Libère la mémoire GPU
        torch.cuda.empty_cache()
    
    # Sort results by recall
    results_sorted = sorted(results, key=lambda x: x.get('val_recall', 0), reverse=True)
    
    # Display results
    print("\n" + "=" * 70)
    print("🏆 RÉSULTATS - TOP 5 CONFIGURATIONS")
    print("=" * 70)
    
    for i, result in enumerate(results_sorted[:5], 1):
        print(f"\n🥇 #{i} - Recall: {result['val_recall']:.4f}")
        print(f"   Learning Rate: {result['learning_rate']}")
        print(f"   Batch Size: {result['batch_size']}")
        print(f"   Dropout: {result['dropout']}")
        print(f"   Focal Gamma: {result['focal_gamma']}")
        print(f"   Hidden Dim: {result['hidden_dim']}")
        print(f"   Backbone: {result['backbone']}")
    
    # Save best config
    best = results_sorted[0]
    best_config = {
        'project': {'name': 'dr_best_config', 'seed': 42, 'device': 'cuda'},
        'task': {
            'name': 'aptos_binary',
            'num_classes': 2,
            'class_names': ['No DR', 'DR Present'],
            'label_mapping': {0:0, 1:1, 2:1, 3:1, 4:1},
        },
        'data': {
            'data_dir': 'data/aptos2019',
            'train_csv': 'data/aptos2019/train.csv',
            'image_col': 'id_code',
            'label_col': 'diagnosis',
            'image_dir': 'data/aptos2019/train_images',
            'image_size': 224,
            'augmentation': {
                'enabled': True,
                'horizontal_flip_prob': 0.5,
                'vertical_flip_prob': 0.3,
                'rotation_degrees': 15,
                'brightness_limit': 0.15,
                'contrast_limit': 0.15,
            },
            'normalize': {
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225],
            },
            'split': {'train_ratio': 0.7, 'val_ratio': 0.15, 'test_ratio': 0.15, 'stratify': True},
            'class_balancing': {
                'method': 'focal',
                'focal_loss': {'gamma': best['focal_gamma'], 'alpha': None},
            },
        },
        'model': {
            'backbone': best['backbone'],
            'pretrained': True,
            'freeze_backbone': False,
            'freeze_until_layer': None,
            'classifier': {
                'hidden_dim': best['hidden_dim'],
                'dropout': best['dropout'],
                'num_hidden_layers': 1,
                'activation': 'relu',
                'use_batch_norm': True,
            },
        },
        'training': {
            'batch_size': best['batch_size'],
            'num_epochs': 100,
            'num_workers': 4,
            'optimizer': {
                'name': 'AdamW',
                'lr': best['learning_rate'],
                'weight_decay': 0.01,
            },
            'scheduler': {
                'name': 'CosineAnnealingLR',
                'T_max': 100,
                'eta_min': 1e-6,
            },
            'early_stopping': {
                'enabled': True,
                'monitor': 'val_recall',
                'mode': 'max',
                'patience': 15,
                'min_delta': 0.001,
            },
            'checkpoint': {
                'save_best': True,
                'save_last': True,
                'metric': 'val_recall',
            },
        },
    }
    
    # Save to file
    with open('configs/best_from_gridsearch.json', 'w') as f:
        json.dump(best_config, f, indent=2)
    
    print(f"\n💾 Meilleure config sauvegardée: configs/best_from_gridsearch.json")
    print(f"\n🚀 Pour lancer l'entraînement final:")
    print(f"   python -m src.training.train --config configs/best_from_gridsearch.json")
    
    return results_sorted


if __name__ == "__main__":
    grid_search()
