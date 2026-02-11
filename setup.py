"""
Setup and environment check for training on local GPU (GTX 1650).
Run this first to verify your setup.
"""

import torch
import subprocess
import sys

def check_gpu():
    """Check GPU availability and specs."""
    print("=" * 60)
    print("🔍 VÉRIFICATION DU SYSTÈME")
    print("=" * 60)
    
    # Check CUDA
    cuda_available = torch.cuda.is_available()
    print(f"\n✅ PyTorch installé: {torch.__version__}")
    print(f"{'✅' if cuda_available else '❌'} CUDA disponible: {cuda_available}")
    
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🎮 GPU: {gpu_name}")
        print(f"💾 VRAM Totale: {vram_total:.2f} GB")
        
        # GTX 1650 specific warning
        if "1650" in gpu_name:
            print("\n⚠️  GTX 1650 détecté (4GB VRAM)")
            print("   → Configuration optimale: batch_size=8, EfficientNet-B0")
            print("   → Mixed precision activé pour économiser VRAM")
    else:
        print("\n❌ AUCUN GPU DÉTECTÉ")
        print("   → Training sera très lent sur CPU")
        print("   → Installe les drivers NVIDIA: https://www.nvidia.com/drivers")
        return False
    
    # Check RAM
    import psutil
    ram_gb = psutil.virtual_memory().total / 1e9
    print(f"\n💾 RAM Système: {ram_gb:.1f} GB")
    
    if ram_gb < 12:
        print("⚠️  RAM insuffisante (< 12GB). Risque de ralentissements.")
    
    print("\n" + "=" * 60)
    return cuda_available

def install_requirements():
    """Install required packages."""
    print("\n📦 Installation des dépendances...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("✅ Installation terminée!")

if __name__ == "__main__":
    print("🚀 Diabetic Retinopathy - Setup GPU")
    
    gpu_ok = check_gpu()
    
    if gpu_ok:
        response = input("\nContinuer avec l'installation? (o/n): ")
        if response.lower() == 'o':
            install_requirements()
            print("\n✅ Setup complet! Prêt pour l'entraînement.")
            print("\nProchaine étape: télécharge le dataset APTOS 2019")
            print("→ kaggle competitions download -c aptos2019-blindness-detection")
        else:
            print("Installation annulée.")
    else:
        print("\n❌ Résous les problèmes GPU avant de continuer.")
        print("1. Installe les drivers NVIDIA")
        print("2. Installe CUDA Toolkit")
        print("3. Réinstalle PyTorch avec CUDA support")
