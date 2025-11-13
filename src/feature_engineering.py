import pandas as pd
from sklearn.preprocessing import StandardScaler
import os
import pickle

def feature_engineering(df):
    """Feature scaling and transformation"""
    scaler = StandardScaler()
    num_cols = ['amount', 'previous_transactions']

    df[num_cols] = scaler.fit_transform(df[num_cols])

    os.makedirs("artifacts", exist_ok=True)
    df.to_csv("artifacts/feature_data.csv", index=False)

    with open("artifacts/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("✅ Feature engineering complete — files saved:")
    print("   - artifacts/feature_data.csv")
    print("   - artifacts/scaler.pkl")

    return df, scaler

if __name__ == "__main__":
    df = pd.read_csv("artifacts/processed_data.csv")
    feature_df, scaler = feature_engineering(df)
    print(feature_df.head())
