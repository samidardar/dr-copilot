"""
Download and prepare APTOS 2019 dataset.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_dataset(data_dir="data/aptos2019"):
    """
    Prepare dataset splits.
    Assumes you have downloaded APTOS 2019 to data_dir.
    """
    print("📁 Préparation du dataset...")
    
    # Create splits directory
    splits_dir = os.path.join(data_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    
    # Load train.csv
    train_csv = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_csv):
        print(f"❌ Fichier non trouvé: {train_csv}")
        print("   Télécharge le dataset d'abord:")
        print("   kaggle competitions download -c aptos2019-blindness-detection")
        return
    
    df = pd.read_csv(train_csv)
    print(f"📊 Total images: {len(df)}")
    print(f"📊 Distribution:\n{df['diagnosis'].value_counts().sort_index()}")
    
    # Stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df['diagnosis'], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df['diagnosis'], random_state=42
    )
    
    # Save splits
    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False)
    
    print(f"\n✅ Splits créés:")
    print(f"   Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"   Val: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"   Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

if __name__ == "__main__":
    prepare_dataset()
