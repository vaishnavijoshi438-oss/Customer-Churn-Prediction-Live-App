
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_telco_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load data and model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Test split
_, X_test, _, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predictions
predictions = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, predictions))

# Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["Retained", "Churned"]
)

plt.title("Customer Churn - Confusion Matrix")
plt.tight_layout()
plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=300)
plt.close()

print("Confusion matrix saved.")

# Permutation Feature Importance
print("\nCalculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
}).sort_values("Importance", ascending=False)

# Save CSV
csv_path = REPORT_DIR / "feature_importance.csv"
importance_df.to_csv(csv_path, index=False)

# Save feature importance chart
plt.figure(figsize=(10, 7))

top_features = importance_df.head(15).sort_values("Importance")

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance (ROC-AUC decrease)")
plt.title("Top 15 Customer Churn Drivers")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "feature_importance.png",
    dpi=300
)
plt.close()

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))

print("\nEvaluation completed!")
print(f"CSV saved: {csv_path}")
