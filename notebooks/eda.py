
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_telco_churn.csv")

sns.set_theme(style="whitegrid")

# 1. Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("reports/churn_distribution.png")
plt.show()

# 2. Churn by Contract
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("reports/churn_by_contract.png")
plt.show()

# 3. Monthly Charges by Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.savefig("reports/monthly_charges_churn.png")
plt.show()

# 4. Churn Rate
print("Overall Churn Rate:")
print(round((df["Churn"].eq("Yes").mean()) * 100, 2), "%")

print("\nChurn by Contract:")
print(pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100)

print("\nEDA completed!")
