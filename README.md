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

## Final Cleaning Results
The cleaned modeling dataset is saved to:

`data/processed/telco_churn_cleaned.csv`

Final cleaned shape:
- 69,946 rows
- 22 columns

Key cleaning issues found:
- 54 rows removed because `Churn` was `Unknown`
- 1,162 negative tenure values in the raw data
- 575 tenure values above the valid 0 to 72 range
- 857 `MonthlyCharges` values above 300
- 4,474 `TotalCharges` conversion problems
- 198 negative `TotalCharges` values
- 834 extremely high `TotalCharges` values above the validity threshold

## Important EDA Findings
The exploratory analysis shows that churn is not evenly distributed across customer segments.

Notable patterns:
- Overall churn rate is about 46.89%
- Month-to-month contracts have the highest churn rate at 69.81%
- One-year contracts churn at 19.94%
- Two-year contracts churn at 5.01%
- The clearest churn pattern is contract length
- Numeric differences between churned and retained customers are modest compared with the contract effect

Saved charts:

![Churn Distribution](visuals/churn_distribution.png)
![Churn by Contract](visuals/churn_by_contract.png)
![Churn by Tenure Group](visuals/churn_by_tenure_group.png)
![Monthly Charges by Churn](visuals/monthly_charges_by_churn.png)

## Statistical Test Summary
Statistical testing was used to check whether churn is associated with key categorical and numeric variables.

Summary:
- `Contract` was the strongest statistically significant relationship with churn
- Chi-square test for `Contract`: p-value < 1e-300
- Other categorical features in the test set did not show strong statistical significance at the 0.05 level
- Numeric comparisons for tenure, monthly charges, and total charges used Mann-Whitney U tests and were not strongly significant in this run

## Model Comparison
All models were trained using a leakage-safe sklearn pipeline with train/test split performed before fitting imputers, scalers, and encoders.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7721 | 0.7013 | 0.8954 | 0.7866 | 0.7921 |
| Random Forest | 0.7582 | 0.6982 | 0.8529 | 0.7679 | 0.7906 |
| Gradient Boosting | 0.7721 | 0.7013 | 0.8951 | 0.7864 | 0.7885 |

Best model:
- Logistic Regression

Saved model artifacts:
- `models/logistic_regression.joblib`
- `models/random_forest.joblib`
- `models/gradient_boosting.joblib`
- `models/best_churn_model.joblib`

## Optional Deep Learning Experiment
This repository also includes an optional TensorFlow/Keras experiment for comparison purposes only.

The experiment:
- uses the same cleaned dataset and leakage-safe train/test split
- applies similar preprocessing with median imputation, scaling, and missing categorical handling
- trains a simple MLP with dropout and early stopping

Saved deep learning outputs:
- `reports/deep_learning_metrics.csv`
- `visuals/deep_learning_training_curve.png`
- `models/deep_learning_churn_model.keras`

Deep learning result from the current run:
- ROC AUC: 0.7909

This did not beat the best sklearn pipeline, so Logistic Regression remains the recommended main model because it is both stronger on ROC-AUC in this run and easier to interpret.

## Model Interpretation
The best model was logistic regression, which keeps the workflow interpretable for business stakeholders.

Most important coefficient signals:
- `Contract_Month-to-month` increased churn risk
- `Contract_Two year` strongly reduced churn risk
- `Contract_One year` also reduced churn risk
- `MonthlyCharges` and `TotalCharges` had smaller positive effects

Saved interpretation files:
- `reports/model_interpretation.md`
- `reports/logistic_regression_coefficients.csv`
- `visuals/top_logistic_coefficients.png`

Saved evaluation charts:

![Confusion Matrix](visuals/confusion_matrix.png)
![ROC Curve](visuals/roc_curve.png)
![Precision Recall Curve](visuals/precision_recall_curve.png)

## Business Recommendations
- Prioritize retention campaigns for month-to-month customers
- Encourage longer contract terms where appropriate
- Focus early-life customers with low tenure and weak support engagement
- Use churn scoring to support, not replace, human retention strategy
- Review pricing or offer design for segments with higher churn sensitivity

## Planned Workflow
1. Audit the raw dataset for quality issues
2. Clean and standardize the data
3. Perform exploratory analysis
4. Run statistical significance tests
5. Train interpretable churn models
6. Compare model performance
7. Save all outputs to the repository folders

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
Results in this README were generated by running the repository pipeline locally from the raw CSV included in the project.

## Project Landing Page
The GitHub Pages landing page for this project is available here:

https://b3d012.github.io/Telco-Churn-Data-Preparation-and-Prediction/
