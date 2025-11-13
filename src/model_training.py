import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn
import pickle
import os


def train_model_with_tuning(df):
    """Train RandomForest with GridSearchCV and log all results in MLflow"""

    X = df.drop('fraud', axis=1)
    y = df['fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [5, 8, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'class_weight': ['balanced']
    }

    # MLflow experiment setup
    mlflow.set_experiment("CreditCardFraudDetection_GridSearch")

    base_model = RandomForestClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        verbose=2,
        scoring='f1'
    )

    # Start MLflow tracking for Grid Search
    with mlflow.start_run(run_name="RandomForest_GridSearch") as parent_run:
        grid_search.fit(X_train, y_train)

        # Loop through all parameter combinations
        for i, (params, mean_score, _) in enumerate(zip(
            grid_search.cv_results_['params'],
            grid_search.cv_results_['mean_test_score'],
            grid_search.cv_results_['std_test_score']
        )):
            with mlflow.start_run(
                run_name=f"GridSearch_Run_{i+1}",
                nested=True
            ) as child_run:
                mlflow.log_params(params)
                mlflow.log_metric("mean_f1_cv", mean_score)

        # Best model details
        best_params = grid_search.best_params_
        best_model = grid_search.best_estimator_

        # Evaluate best model
        y_pred = best_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print("\n✅ Best Parameters:", best_params)
        print(f"Metrics => Accuracy: {acc:.3f}, Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")

        # Log final model to MLflow
        mlflow.log_params(best_params)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)

        # Save and log model
        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/fraud_detection_model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)
        mlflow.sklearn.log_model(best_model, "model")

    return best_model, X_test, y_test


if __name__ == "__main__":
    df = pd.read_csv("artifacts/feature_data.csv")
    model, X_test, y_test = train_model_with_tuning(df)
