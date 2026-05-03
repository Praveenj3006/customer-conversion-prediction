import numpy as np
import pandas as pd
from pathlib import Path


np.random.seed(42)


OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

n = 10_000


income = np.random.lognormal(mean=11.0, sigma=0.45, size=n).round(2)
credit_score = np.random.normal(loc=700, scale=60, size=n).clip(300, 850).round(0)
loan_amount = np.random.normal(loc=250_000, scale=90_000, size=n).clip(25_000, 800_000).round(2)
property_value = (loan_amount * np.random.uniform(1.15, 2.2, size=n)).round(2)
interest_rate = np.random.normal(loc=6.5, scale=1.1, size=n).clip(3.0, 12.0).round(2)
debt_to_income = np.random.normal(loc=0.34, scale=0.12, size=n).clip(0.05, 0.75).round(3)
tenure_months = np.random.randint(1, 121, size=n)
monthly_payment = ((loan_amount * (interest_rate / 100 / 12)) / 
                   (1 - (1 + interest_rate / 100 / 12) ** -360)).round(2)

savings_balance = np.random.lognormal(mean=9.5, sigma=0.8, size=n).round(2)
num_prior_loans = np.random.poisson(lam=1.2, size=n)
application_completion_pct = np.random.uniform(0.2, 1.0, size=n).round(3)
website_visits_30d = np.random.poisson(lam=5, size=n)
time_on_site_minutes = np.random.gamma(shape=2.0, scale=6.0, size=n).round(2)
email_engagement_score = np.random.beta(a=2, b=5, size=n).round(3)
home_equity_pct = np.random.uniform(0.05, 0.8, size=n).round(3)


employment_type = np.random.choice(
    ["Full-time", "Self-employed", "Contractor", "Part-time", "Unemployed"],
    size=n,
    p=[0.58, 0.18, 0.10, 0.09, 0.05]
)

region = np.random.choice(
    ["West", "South", "Midwest", "Northeast"],
    size=n,
    p=[0.32, 0.28, 0.22, 0.18]
)

property_type = np.random.choice(
    ["Single-family", "Condo", "Townhouse", "Multi-family"],
    size=n,
    p=[0.55, 0.22, 0.15, 0.08]
)

acquisition_channel = np.random.choice(
    ["Organic Search", "Paid Search", "Referral", "Email", "Partner"],
    size=n,
    p=[0.30, 0.25, 0.18, 0.15, 0.12]
)

loan_purpose = np.random.choice(
    ["Home Improvement", "Debt Consolidation", "Education", "Investment", "Emergency"],
    size=n,
    p=[0.35, 0.30, 0.12, 0.13, 0.10]
)

df = pd.DataFrame({
    "income": income,
    "credit_score": credit_score,
    "loan_amount": loan_amount,
    "property_value": property_value,
    "interest_rate": interest_rate,
    "debt_to_income": debt_to_income,
    "tenure_months": tenure_months,
    "monthly_payment": monthly_payment,
    "savings_balance": savings_balance,
    "num_prior_loans": num_prior_loans,
    "application_completion_pct": application_completion_pct,
    "website_visits_30d": website_visits_30d,
    "time_on_site_minutes": time_on_site_minutes,
    "email_engagement_score": email_engagement_score,
    "home_equity_pct": home_equity_pct,
    "employment_type": employment_type,
    "region": region,
    "property_type": property_type,
    "acquisition_channel": acquisition_channel,
    "loan_purpose": loan_purpose
})

logit = (
    -3.0
    + 0.006 * (df["credit_score"] - 650)
    + 2.8 * df["application_completion_pct"]
    + 1.2 * df["email_engagement_score"]
    + 0.08 * df["website_visits_30d"]
    - 3.0 * df["debt_to_income"]
    - 0.18 * df["interest_rate"]
    + 0.000002 * df["savings_balance"]
)

probability = 1 / (1 + np.exp(-logit))
df["conversion"] = np.random.binomial(1, probability)

missing_rates = {
    "income": 0.06,
    "credit_score": 0.08,
    "employment_type": 0.12,
    "property_value": 0.05,
    "debt_to_income": 0.07,
    "savings_balance": 0.10,
    "email_engagement_score": 0.09,
    "loan_purpose": 0.06
}

for column, rate in missing_rates.items():
    missing_indices = np.random.choice(df.index, size=int(n * rate), replace=False)
    df.loc[missing_indices, column] = np.nan

output_path = OUTPUT_DIR / "simulated_customer_conversion_data.csv"
df.to_csv(output_path, index=False)

print(f"Dataset generated successfully: {output_path}")
print(f"Shape: {df.shape}")
print("\nTarget distribution:")
print(df["conversion"].value_counts(normalize=True).round(3))
print("\nMissing value percentage:")
print((df.isnull().mean() * 100).round(2))