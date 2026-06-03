# Telco Churn Data Preparation and Prediction

## Project Summary
This project is a recruiter-friendly end-to-end data science portfolio repository focused on telecom customer churn.
It is designed to clean a messy raw dataset, audit data quality issues, perform exploratory and statistical analysis, and train interpretable churn prediction models.

The repository is structured to support a reproducible workflow from raw data to analysis outputs and model artifacts.
Results will be generated after running the pipeline.

## Business Problem
Telecom companies lose revenue when customers leave unexpectedly. The business goal is to identify churn risk early so the team can improve retention efforts, target interventions, and prioritize customers who may need support.

This project aims to answer:
- Which customer attributes are most associated with churn?
- What data quality issues must be handled before modeling?
- Which interpretable model performs well enough for business use?

## Dataset Description
The project uses a telecom churn dataset stored locally at:

`data/raw/telco_customer_data_v2.csv`

The raw file is intentionally kept separate from processed outputs so the original data remains unchanged. The cleaning pipeline is expected to handle common issues such as missing values, inconsistent labels, messy categorical values, and feature leakage risks.

## Main Technical Skills Shown
- Python for data preparation and modeling
- Pandas and NumPy for data wrangling
- Matplotlib and Seaborn for visualization
- SciPy and Statsmodels for statistical analysis
- Scikit-learn for preprocessing, modeling, and evaluation
- Joblib for saving reusable model artifacts
- Notebook-based storytelling and reproducible reporting

## Planned Workflow
1. Audit the raw dataset for data types, missing values, duplicates, and label quality
2. Clean and standardize the data into a modeling-ready processed dataset
3. Perform exploratory data analysis to understand churn patterns
4. Run statistical analysis to test meaningful relationships
5. Train interpretable churn prediction models
6. Evaluate model performance and compare results
7. Save outputs to `data/processed/`, `models/`, `reports/`, and `visuals/`

## Repository Structure
```text
Telco-Churn-Data-Preparation-and-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── telco_customer_data_v2.csv
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_audit.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── statistical_analysis.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── utils.py
├── notebooks/
│   ├── 01_data_audit_and_cleaning.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   └── 04_churn_modeling.ipynb
├── visuals/
├── reports/
└── models/
```

## How to Run the Project
1. Create and activate a virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebooks in order, or run the scripts from `src/`
4. Start with the data audit and cleaning workflow
5. Use the cleaned data from `data/processed/` for analysis and modeling

Example script execution:
```bash
python -m src.data_audit
python -m src.clean_data
python -m src.eda
python -m src.statistical_analysis
python -m src.train_model
python -m src.evaluate_model
```

## Expected Outputs
- Cleaned datasets saved to `data/processed/`
- EDA charts saved to `visuals/`
- Statistical summaries saved to `reports/`
- Trained model artifacts saved to `models/`
- Evaluation results and comparison tables generated after running the pipeline

## Data Cleaning and Target Leakage Notes
- The raw dataset in `data/raw/` should remain unchanged
- Cleaning steps should be reproducible and documented
- Feature engineering must avoid using the target label or any post-churn information
- Any columns that directly encode churn outcomes should be removed before training
- Train/test splitting should happen after the cleaning process and before model fitting
- All transformations used for modeling should be fit only on training data to avoid leakage

## Next Steps
The repository is scaffolded and ready for implementation. The next phase is to build the cleaning pipeline, exploratory notebooks, and interpretable churn models.
