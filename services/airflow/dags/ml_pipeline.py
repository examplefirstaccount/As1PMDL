import os
from datetime import datetime

from airflow.models.dag import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/app")
API_URL = os.getenv("API_URL", "http://api:8000")

with DAG(
    dag_id='ml_pipeline_california_housing',
    start_date=datetime(2024, 1, 1),
    schedule_interval='*/5 * * * *', # Run every 5 minutes
    catchup=False,
    tags=['ml_pipeline', 'california_housing'],
    default_args={
        'owner': 'airflow',
        'depends_on_past': False,
        'email_on_failure': False,
        'email_on_retry': False,
        'retries': 1,
    }
) as dag:
    # Task 1: Data Engineering
    # Runs the data_engineering.py script
    data_engineering = BashOperator(
        task_id='data_engineering',
        bash_command=f'python code/datasets/data_engineering.py',
        cwd=PROJECT_ROOT
    )

    # Task 2: Model Engineering
    # Runs the model_engineering.py script
    model_engineering = BashOperator(
        task_id='model_engineering',
        bash_command=f'python code/models/model_engineering.py',
        cwd=PROJECT_ROOT
    )

    # Task 3: Deployment
    # Redeploy api by reloading model via API call
    redeploy_api = BashOperator(
        task_id='redeploy_api',
        bash_command=f'curl -X POST {API_URL}/reload-model || echo "API reload endpoint not available"',
    )

    # Define task dependencies
    data_engineering >> model_engineering >> redeploy_api
