import pandas as pd

df = pd.read_csv("data/simulated_customer_conversion_data.csv")

print("Dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nTarget distribution:")
print(df["conversion"].value_counts())
print(df["conversion"].value_counts(normalize=True).round(3))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSample rows:")
print(df.head())