import logging
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def model_engineering_pipeline(
    mlflow_experiment_name="California_Housing_Prediction"
):
    """
    Performs feature engineering, model training, evaluation, and packaging.
    Logs metrics and model to MLflow, and saves the trained model and scaler.
    """
    train_data_path = os.path.join(os.getenv("DATA_PROC_DIR", "data/processed"), "train.csv")
    test_data_path = os.path.join(os.getenv("DATA_PROC_DIR", "data/processed"), "test.csv")
    model_output_dir = os.getenv("MODEL_DIR", "models")

    logging.info(f"Starting model engineering pipeline for data at {train_data_path}, {test_data_path}")

    # Ensure model output directory exists
    os.makedirs(model_output_dir, exist_ok=True)

    # Load data
    try:
        train_df = pd.read_csv(train_data_path)
        test_df = pd.read_csv(test_data_path)
        logging.info(f"Loaded training data: {train_df.shape}, testing data: {test_df.shape}")
    except FileNotFoundError:
        logging.error("Training or testing data not found. Please ensure data engineering stage completed.")
        raise

    target = 'MedHouseVal'
    features = [col for col in train_df.columns if col != target]

    X_train = train_df[features]
    y_train = train_df[target]
    X_test = test_df[features]
    y_test = test_df[target]

    # Feature Engineering (Scaling)
    logging.info("Applying StandardScaler to features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the scaler for deployment
    scaler_path = os.path.join(model_output_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    logging.info(f"StandardScaler saved to {scaler_path}")

    # MLflow Tracking
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(mlflow_experiment_name)

    with mlflow.start_run():
        # Model Training
        logging.info("Training RandomForestRegressor model...")
        n_estimators = 100
        max_depth = 10
        random_state = 42

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)
        logging.info("Model training complete.")

        # Model Evaluation
        logging.info("Evaluating model performance...")
        y_pred = model.predict(X_test_scaled)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        logging.info(f"Test MSE: {mse:.4f}")
        logging.info(f"Test RMSE: {rmse:.4f}")
        logging.info(f"Test MAE: {mae:.4f}")
        logging.info(f"Test MAPE: {mape:.4f}")
        logging.info(f"Test R2: {r2:.4f}")

        # Log parameters and metrics to MLflow
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        mlflow.log_metrics({
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "mape": mape,
            "r2_score": r2
        })

        # Log model to MLflow
        input_example = X_test_scaled[:1]
        signature = mlflow.models.infer_signature(X_test_scaled, y_pred)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            registered_model_name="CaliforniaHousingRegressor",
            input_example=input_example,
            signature=signature
        )
        logging.info("Model and metrics logged to MLflow.")

        # Model Packaging (saving to file system for direct deployment)
        model_path = os.path.join(model_output_dir, "california_housing_model.pkl")
        joblib.dump(model, model_path)
        logging.info(f"Trained model saved to {model_path}")

    logging.info("Model engineering pipeline completed.")


if __name__ == "__main__":
    model_engineering_pipeline()
