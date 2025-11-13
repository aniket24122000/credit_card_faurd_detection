import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def evaluate_model(X_test, y_test, model_path="artifacts/fraud_detection_model.pkl"):
    """Evaluate trained model"""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    y_pred = model.predict(X_test)

    print("\n✅ Model Evaluation Results:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
    print("Precision:", round(precision_score(y_test, y_pred), 3))
    print("Recall:", round(recall_score(y_test, y_pred), 3))
    print("F1 Score:", round(f1_score(y_test, y_pred), 3))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    from model_training import train_model
    df = pd.read_csv("artifacts/feature_data.csv")
    model, X_test, y_test = train_model(df)
    evaluate_model(X_test, y_test)
