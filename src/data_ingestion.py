import pandas as pd
import os

def load_data(file_path):
    """Loads dataset from CSV"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    df = pd.read_csv(file_path)
    print(f"✅ Data loaded successfully with shape {df.shape}")
    return df

if __name__ == "__main__":
    df = load_data("data/credit_card_fraud.csv")
    print(df.head())
