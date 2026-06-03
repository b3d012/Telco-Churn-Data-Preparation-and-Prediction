# Model Interpretation

Best model: **Logistic Regression**

## Test-set performance

- accuracy: 0.7721
- precision: 0.7013
- recall: 0.8954
- f1: 0.7866
- roc_auc: 0.7921

## Key takeaways

- Top positive coefficients: cat__Contract_Month-to-month, cat__Dependents_Missing, cat__SeniorCitizen_Missing, num__missingindicator_tenure, num__TotalCharges
- Top negative coefficients: cat__Contract_Two year, cat__Contract_One year, cat__Partner_Missing, cat__SeniorCitizen_Yes, cat__Dependents_No

## Business interpretation

The model is intended to help prioritize customers for retention outreach rather than replace business judgment.
Features associated with higher churn risk should be reviewed alongside retention programs and customer support policies.