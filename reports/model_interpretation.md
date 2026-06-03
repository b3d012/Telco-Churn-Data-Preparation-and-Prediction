# Model Interpretation

Best model: **Logistic Regression**

## Test-set performance

- accuracy: 0.7721
- precision: 0.7013
- recall: 0.8954
- f1: 0.7866
- roc_auc: 0.7909

## Key takeaways

- Top positive coefficients: cat__Contract_Month-to-month, num__TotalCharges, num__MonthlyCharges
- Top negative coefficients: cat__Contract_Two year, cat__Contract_One year, cat__StreamingMovies_Yes, cat__Partner_No, cat__OnlineBackup_No

## Business interpretation

The model is intended to help prioritize customers for retention outreach rather than replace business judgment.
Features associated with higher churn risk should be reviewed alongside retention programs and customer support policies.