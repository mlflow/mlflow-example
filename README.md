# Example MLflow project
This is a simple example ML project that demonstrates how to use [MLflow](https://mlflow.org/) to track machine learning experiments using the Wine Quality dataset.

## 📁 Project Structure
.
├── conda.yaml # Conda environment dependencies
├── LICENSE.txt # License file
├── MLproject # MLflow project configuration
├── README.md # Project description (this file)
├── train.py # Training script
└── wine-quality.csv # Dataset

## 📦 Requirements

- Python 3.7+
- MLflow
- scikit-learn
- pandas
- numpy

You can install dependencies using:

```bash
pip install -r requirements.txt
Or using the conda.yaml file:

bash
Copy
Edit
conda env create -f conda.yaml
conda activate mlflow-env
🧪 Running the Training Script
To run the training script with MLflow:

bash
Copy
Edit
python train.py 0.5 0.5
Or with MLflow CLI:

bash
Copy
Edit
mlflow run . -P alpha=0.5 -P l1_ratio=0.5
📈 Logged Metrics
This project logs the following metrics:

RMSE (Root Mean Squared Error)

MAE (Mean Absolute Error)

R² (R-squared)

The trained model is also saved and logged with MLflow
📚 Dataset Info
The dataset used is the Wine Quality dataset from UCI Machine Learning Repository.

css
Copy
Edit
P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
"Modeling wine preferences by data mining from physicochemical properties".
Decision Support Systems, Elsevier, 47(4):547-553, 2009.