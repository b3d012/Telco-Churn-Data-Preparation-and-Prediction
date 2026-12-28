# Telco Churn Data Preparation and Prediction

## Project Summary
This project is an end-to-end telecom churn portfolio repository built to demonstrate professional data preparation, exploratory analysis, statistical testing, and interpretable churn modeling.

The workflow starts with a messy raw customer file, cleans it into a modeling-ready dataset, explores churn behavior, tests key relationships statistically, and compares multiple sklearn models using a leakage-safe pipeline.

## Business Problem
Telecom providers lose revenue when customers leave. The goal of this project is to identify churn risk early enough to prioritize retention outreach, improve customer experience, and focus attention on the customers most likely to leave.

## Dataset Description
The repository uses a local CSV stored at:

`data/raw/telco_customer_data_v2.csv`

Raw dataset shape:
- 70,000 rows
- 21 columns

Main fields:
- `customerID`
- customer demographics and account attributes
- service flags
- billing information
- `Churn`

The raw file is intentionally messy and contains inconsistent labels, invalid numeric values, and a noisy target field.

## Main Technical Skills Shown
- Python data wrangling with pandas and NumPy
- Visualization with matplotlib and seaborn
- Statistical testing with SciPy
- Machine learning with scikit-learn
- Pipeline-based preprocessing with `ColumnTransformer`
- Model persistence with joblib
- Notebook-based reporting and portfolio presentation

## Implementation workflow

- Audit and standardize inconsistent values and unknown target labels; preserve the raw file.
- Explore churn patterns with segment analysis, visualizations and statistical tests.
- Fit imputation, scaling and encoding on training data only, using `ColumnTransformer` and scikit-learn pipelines.
- Compare logistic regression, random forest and gradient boosting, with an optional TensorFlow/Keras MLP baseline.
- Inspect model coefficients and generate evaluation and interpretation artifacts.

The cleaned data, audit summaries, statistical tests and model reports remain in `data/processed/`, `reports/`, `visuals/` and `models/` as applicable. The workflow is an academic dataset study, not a deployed customer retention service.

## Repository Structure
```text
Telco-Churn-Data-Preparation-and-Prediction/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- data/
|   |-- raw/
|   |   `-- telco_customer_data_v2.csv
|   `-- processed/
|       `-- telco_churn_cleaned.csv
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_audit.py
|   |-- clean_data.py
|   |-- eda.py
|   |-- statistical_analysis.py
|   |-- train_model.py
|   |-- evaluate_model.py
|   `-- utils.py
|-- notebooks/
|   |-- 01_data_audit_and_cleaning.ipynb
|   |-- 02_exploratory_data_analysis.ipynb
|   |-- 03_statistical_analysis.ipynb
|   `-- 04_churn_modeling.ipynb
|-- visuals/
|-- reports/
`-- models/
```

## How to Run the Project
1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline in this order:
   ```bash
   python -m src.data_audit
   python -m src.clean_data
   python -m src.eda
   python -m src.statistical_analysis
   python -m src.train_model
   python -m src.evaluate_model
   ```
4. Open the notebooks if you want a narrative walkthrough

## Expected Outputs
- Audit summary CSV in `reports/`
- Cleaned dataset in `data/processed/`
- EDA summary CSV in `reports/`
- Statistical test results in `reports/`
- Model comparison metrics in `reports/`
- Saved model artifacts in `models/`
- Visualizations in `visuals/`

## Notes on Data Cleaning and Target Leakage
- The raw file in `data/raw/` is never overwritten
- `Churn` is cleaned into a single binary target column called `ChurnBinary`
- Rows with unknown churn labels are removed from modeling
- `customerID` is excluded from all model features
- `Churn` and `ChurnBinary` are both dropped from `X`
- Train/test split happens before preprocessing is fit
- Imputers, scalers, and encoders are fit only on the training set
- One-hot encoding is applied only to predictor columns, not to the target

## Notes
The report and visualization artifacts were generated locally from the raw CSV using the repository pipeline.

## Project Landing Page
The GitHub Pages landing page for this project is available here:

https://b3d012.github.io/Telco-Churn-Data-Preparation-and-Prediction/
