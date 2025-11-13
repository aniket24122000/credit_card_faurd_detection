import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

def preprocess_data(df):
    """Preprocess the raw data"""
    df = df.drop(['transaction_id', 'customer_id', 'transaction_time'], axis=1)

    cat_cols = ['merchant', 'category', 'location', 'device_type', 'is_international']
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    os.makedirs("artifacts", exist_ok=True)
    df.to_csv("artifacts/processed_data.csv", index=False)
    print("✅ Data preprocessing complete — saved to artifacts/processed_data.csv")
    return df, label_encoders

if __name__ == "__main__":
    df = pd.read_csv("data/credit_card_fraud.csv")
    processed_df, encoders = preprocess_data(df)
    print(processed_df.head())
