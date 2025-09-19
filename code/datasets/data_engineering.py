import logging
import os

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def data_engineering_pipeline(
    test_size=0.2,
    random_state=42
):
    """
    Performs data loading, cleaning (imputation, outlier removal), and splitting.
    Saves processed training and testing data to CSV files.
    """
    raw_data_path = os.path.join(os.getenv("DATA_RAW_DIR", "data/raw"), "california_housing.csv")
    processed_data_dir = os.getenv("DATA_PROC_DIR", "data/processed")

    logging.info(f"Starting data engineering pipeline for {raw_data_path}")

    # Ensure processed data directory exists
    os.makedirs(processed_data_dir, exist_ok=True)

    # 1. Data Loading
    try:
        df = pd.read_csv(raw_data_path)
        logging.info(f"Successfully loaded data from {raw_data_path}. Shape: {df.shape}")
    except FileNotFoundError:
        logging.error(f"Raw data file not found at {raw_data_path}. Please run setup_data.py first.")
        raise

    # Store feature names and target name
    target = 'MedHouseVal'
    features = [col for col in df.columns if col != target]

    # 2. Data Cleaning
    logging.info("Starting data cleaning...")

    # Impute missing values
    logging.info("Imputing missing values with median strategy...")
    imputer = SimpleImputer(strategy='median')
    df[features] = imputer.fit_transform(df[features])
    logging.info(f"Missing values after imputation: {df[features].isnull().sum().sum()}")

    # Outlier removal (using IQR for 'MedInc' as an example)
    logging.info("Removing outliers for 'MedInc' using IQR method...")
    Q1 = df['MedInc'].quantile(0.25)
    Q3 = df['MedInc'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df_cleaned = df[(df['MedInc'] >= lower_bound) & (df['MedInc'] <= upper_bound)]
    logging.info(f"Original data shape: {df.shape}, Cleaned data shape after outlier removal: {df_cleaned.shape}")
    logging.info(f"Removed {df.shape[0] - df_cleaned.shape[0]} outliers from 'MedInc'.")
    df = df_cleaned.copy() # Use the cleaned dataframe

    # 3. Data Splitting
    logging.info(f"Splitting data into training and testing sets (test_size={test_size})...")
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)

    train_output_path = os.path.join(processed_data_dir, "train.csv")
    test_output_path = os.path.join(processed_data_dir, "test.csv")

    train_df.to_csv(train_output_path, index=False)
    test_df.to_csv(test_output_path, index=False)

    logging.info(f"Training data saved to {train_output_path}. Shape: {train_df.shape}")
    logging.info(f"Testing data saved to {test_output_path}. Shape: {test_df.shape}")
    logging.info("Data engineering pipeline completed.")


if __name__ == "__main__":
    data_engineering_pipeline()
