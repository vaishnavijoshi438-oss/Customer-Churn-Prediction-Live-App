
import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Remove customerID because it is only an identifier
df.drop(columns=["customerID"], inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values after conversion
print("Missing values after conversion:")
print(df.isnull().sum())

# Fill missing TotalCharges using median
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Save cleaned dataset
df.to_csv("data/cleaned_telco_churn.csv", index=False)

print("\nCleaned Dataset Shape:", df.shape)
print("\nData cleaning completed successfully!")
