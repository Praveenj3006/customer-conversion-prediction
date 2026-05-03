# Data Scientist Take-Home Assignment

## Overview

This project simulates a real-world data science workflow for a financial platform, focusing on predicting customer conversion. The goal is not just to build a model, but to demonstrate the ability to generate realistic data, handle data challenges, build predictive models, and translate results into business insights.

---

## Problem Statement

The objective of this project is to build a binary classification model that predicts whether a customer will convert (e.g., complete and get approved for a financial product such as a loan or credit card).

From a business perspective, this helps:
- Identify high-intent users early in the funnel
- Improve conversion rates
- Optimize resource allocation (marketing, underwriting, support)

---

## Dataset Design

Since no real dataset was provided, I simulated a dataset representing a financial platform.

### Dataset Characteristics:
- 10,000 observations
- 20 features (mix of numeric and categorical)
- 1 binary target variable: `conversion`

### Feature Categories:

**Numeric Features**
- income
- credit_score
- loan_amount
- property_value
- interest_rate
- debt_to_income
- tenure_months
- monthly_payment
- savings_balance
- num_prior_loans
- application_completion_pct
- website_visits_30d
- time_on_site_minutes
- email_engagement_score
- home_equity_pct

**Categorical Features**
- employment_type
- region
- property_type
- acquisition_channel
- loan_purpose

### Target Variable:
- `conversion` (1 = converted, 0 = not converted)

The dataset was designed to mimic real-world behavior where:
- Conversion depends on financial stability, engagement, and application progress
- Data is noisy and incomplete

---

## Data Challenges

### 1. Missing Data
Missing values were intentionally introduced to simulate real-world issues:
- credit_score: 8%
- employment_type: 12%
- savings_balance: 10%
- others: 5–10%

### 2. Class Imbalance
- Conversion rate ≈ 10%
- Reflects real-world funnel behavior where most users do not convert

---

## Data Preprocessing

The following preprocessing steps were applied:

- **Numeric features:** Median imputation
- **Categorical features:** Mode imputation
- **Encoding:** One-hot encoding for categorical variables
- **Scaling:** Not applied (tree-based models do not require scaling)

---

## Model Development

### Model Choice:
XGBoost (Gradient Boosted Trees)

### Reason:
- Handles non-linear relationships
- Captures feature interactions
- Works well with missing values
- Strong performance on tabular data

---

## Handling Class Imbalance

Two key strategies were applied:

1. **Class Weighting**
   - Used `scale_pos_weight` to emphasize minority class (conversion)

2. **Threshold Tuning**
   - Default threshold (0.5) was adjusted to **0.35**
   - Improved recall for conversion class

---

## Model Performance

| Metric        | Value |
|--------------|------|
| AUC-ROC      | ~0.71 |
| Recall (1)   | 0.55 |
| Precision (1)| 0.20 |
| Accuracy     | 0.73 |

### Interpretation:
- Model has moderate predictive power
- Successfully identifies a majority of converting users
- Acceptable trade-off between precision and recall for business use

---

## Key Insights

Top drivers of conversion:

1. **Application Completion %**
   - Strongest predictor of conversion
   - Indicates user intent

2. **Debt-to-Income Ratio**
   - Higher DTI reduces conversion likelihood

3. **Credit Score**
   - Higher scores correlate with higher conversion

4. **Region**
   - Geographic variation affects conversion behavior

5. **Property Type**
   - Different asset types show different patterns

6. **Employment Type**
   - Stable income profiles convert better

7. **Acquisition Channel**
   - Some channels bring higher intent users

---

## Business Impact

This model can be used to:

- Prioritize high-intent users
- Improve targeting strategies
- Reduce customer acquisition cost
- Optimize product funnel design

Example actions:
- Fast-track high-probability users
- Provide nudges to medium-intent users
- Optimize marketing channels

---

## Trade-offs

- Increasing recall reduces precision (more false positives)
- Threshold tuning is required based on business goals
- Model should be calibrated based on real-world cost functions

---

## Future Improvements

- Use real production data
- Add time-based features (user journey tracking)
- Perform hyperparameter tuning
- Deploy model as API for real-time scoring
- Monitor model drift in production

---

## How to Run

1. Generate dataset:
```bash
python src/01_generate_data.py