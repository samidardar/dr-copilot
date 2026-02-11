"""
Quick Training Script - Test rapide pour vérifier que tout fonctionne.
10 epochs, puis entraînement complet.

Usage: python train_quick.py
"""

import os
import sys
import torch

print("🚀 DÉMARRAGE ENTRAÎNEMENT RAPIDE")
print("=" * 60)

# Check GPU
if not torch.cuda.is_available():
    print("❌ GPU non détecté!")
    print("   Installe les drivers NVIDIA: https://www.nvidia.com/drivers")
    sys.exit(1)

gpu_name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / 1e9

print(f"✅ GPU: {gpu_name}")
print(f"💾 VRAM: {vram:.1f} GB")
print(f"🐍 Python: {sys.version.split()[0]}")
print(f"🔥 PyTorch: {torch.__version__}")
print()

# Check if dataset exists
if not os.path.exists("data/aptos2019/train.csv"):
    print("❌ Dataset non trouvé!")
    print("\n📥 Instructions pour télécharger:")
    print("1. Crée un compte Kaggle: https://www.kaggle.com")
    print("2. Télécharge le dataset:")
    print("   kaggle competitions download -c aptos2019-blindness-detection")
    print("3. Extrait dans: data/aptos2019/")
    print()
    print("Ou utilise la version pré-redimensionnée:")
    print("   https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data")
    sys.exit(1)

# Check if splits exist
if not os.path.exists("data/aptos2019/splits/train.csv"):
    print("📁 Création des splits train/val/test...")
    import subprocess
    subprocess.run([sys.executable, "download_data.py"])

print("✅ Dataset prêt!")
print()

# Import training module
sys.path.insert(0, os.path.dirname(__file__))
from src.training.train import train

# Ask user what to do
print("Que veux-tu faire?")
print("1. Test rapide (10 epochs) - pour vérifier que ça marche")
print("2. Grid Search - trouver les meilleurs hyperparamètres (~2-3h)")
print("3. Entraînement complet - avec config optimisée (~4-6h)")
print()

choice = input("Choix (1/2/3): ").strip()

if choice == "1":
    print("\n⚡ TEST RAPIDE (10 epochs)")
    print("=" * 60)
    
    # Create minimal config for quick test
    config_content = """
project:
  name: "dr_quick_test"
  seed: 42
  device: "cuda"
task:
  name: "aptos_binary"
  num_classes: 2
  class_names: ["No DR", "DR Present"]
  label_mapping:
    0: 0
    1: 1
    2: 1
    3: 1
    4: 1
data:
  data_dir: "data/aptos2019"
  train_csv: "data/aptos2019/train.csv"
  image_col: "id_code"
  label_col: "diagnosis"
  image_dir: "data/aptos2019/train_images"
  image_size: 224
  augmentation:
    enabled: true
    horizontal_flip_prob: 0.5
    vertical_flip_prob: 0.3
    rotation_degrees: 15
    brightness_limit: 0.15
    contrast_limit: 0.15
  normalize:
    mean: [0.485, 0.456, 0.406]
    std: [0.229, 0.224, 0.225]
  split:
    train_ratio: 0.7
    val_ratio: 0.15
    test_ratio: 0.15
    stratify: true
  class_balancing:
    method: "focal"
    focal_loss:
      gamma: 2.0
      alpha: null
model:
  backbone: "efficientnet_b0"
  pretrained: true
  freeze_backbone: false
  freeze_until_layer: null
  classifier:
    hidden_dim: 256
    dropout: 0.5
    num_hidden_layers: 1
    activation: "relu"
    use_batch_norm: true
training:
  batch_size: 8
  num_epochs: 10
  num_workers: 4
  optimizer:
    name: "AdamW"
    lr: 0.0001
    weight_decay: 0.01
  scheduler:
    name: "CosineAnnealingLR"
    T_max: 10
    eta_min: 0.000001
  early_stopping:
    enabled: true
    monitor: "val_recall"
    mode: "max"
    patience: 5
    min_delta: 0.001
  checkpoint:
    save_best: true
    save_last: true
    metric: "val_recall"
evaluation:
  batch_size: 16
  num_workers: 4
  metrics:
    - "accuracy"
    - "precision"
    - "recall"
    - "f1"
    - "auc_roc"
  threshold: 0.5
  save_predictions: true
  analyze_false_negatives: true
inference:
  batch_size: 1
  device: "cuda"
  gradcam:
    enabled: true
    target_layer: "features"
output:
  base_dir: "outputs"
  save_predictions: true
  save_gradcam: true
  log_interval: 10
  plot_confusion_matrix: true
  plot_roc_curve: true
  plot_training_curves: true
"""
    
    with open("configs/quick_test.yaml", "w") as f:
        f.write(config_content)
    
    print("✅ Config créée: configs/quick_test.yaml")
    print("⏱️  Durée estimée: 20-30 minutes")
    print()
    
    input("Appuie sur ENTREE pour démarrer...")
    
    # Start training
    train("configs/quick_test.yaml")
    
    print("\n✅ Test terminé!")
    print("📊 Résultats dans: outputs/dr_quick_test/")
    print()
    print("Si le test est concluant, lance l'entraînement complet:")
    print("   python train_quick.py")
    print("   → Choix 3 (Entraînement complet)")

elif choice == "2":
    print("\n🔬 GRID SEARCH")
    print("=" * 60)
    print("⏱️  Durée estimée: 2-3 heures")
    print("🎯 Objectif: Trouver les meilleurs hyperparamètres")
    print()
    
    input("Appuie sur ENTREE pour démarrer...")
    
    import subprocess
    subprocess.run([sys.executable, "hyperparameter_search.py"])

elif choice == "3":
    print("\n🏆 ENTRAÎNEMENT COMPLET")
    print("=" * 60)
    print("⏱️  Durée estimée: 4-6 heures")
    print("📈 Epochs: 100 avec early stopping")
    print("🎯 Objectif: Meilleur modèle possible")
    print()
    
    # Check if best config exists
    if os.path.exists("configs/best_from_gridsearch.json"):
        print("✅ Config optimisée trouvée (grid search)")
        config_path = "configs/best_from_gridsearch.json"
    else:
        print("ℹ️  Utilisation config GTX 1650 optimisée")
        config_path = "configs/gtx1650_optimized.yaml"
    
    print(f"   Config: {config_path}")
    print()
    
    input("Appuie sur ENTREE pour démarrer...")
    
    train(config_path)
    
    print("\n" + "=" * 60)
    print("🎉 ENTRAÎNEMENT TERMINÉ!")
    print("=" * 60)
    print("\nProchaines étapes:")
    print("1. Évalue le modèle sur le test set")
    print("   python -m src.training.eval --config [CONFIG] --checkpoint [CHECKPOINT]")
    print()
    print("2. Test l'inférence sur une image")
    print("   python -m src.inference.predict --image_path [IMAGE] --config [CONFIG] --checkpoint [CHECKPOINT]")

else:
    print("❌ Choix invalide. Relance le script.")
