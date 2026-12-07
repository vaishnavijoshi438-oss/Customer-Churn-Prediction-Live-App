
# ChurnIQ – Customer Churn Prediction & Intelligence Platform

An end-to-end Machine Learning application that predicts customer churn, identifies high-risk customers, and provides actionable insights to support customer retention strategies.

**Built with Python, Scikit-learn, Streamlit, Pandas and Plotly.**

---

## Live Demo

🚀 **Live Dashboard:** [Open ChurnIQ App](YOUR_STREAMLIT_APP_URL)

💻 **GitHub Repository:** [Customer Churn Prediction Live App](https://github.com/vaishnavijoshi438-oss/Customer-Churn-Prediction-Live-App)

---

## Project Overview

ChurnIQ is an interactive customer intelligence platform designed to help businesses understand customer behavior and predict potential customer churn.

The application combines machine learning, exploratory data analysis, and interactive visualizations to turn customer data into meaningful business insights.

It enables businesses to identify customers who may leave, understand churn patterns, and estimate potential revenue at risk.

## Key Features

### 1. Executive Overview
- Total customer analysis
- Customer churn rate
- Revenue at risk estimation
- Key business performance indicators

### 2. Customer Analytics
- Customer behavior analysis
- Churn distribution
- Contract-based churn analysis
- Interactive Plotly visualizations

### 3. Predict Churn
- Individual customer churn prediction
- Churn probability calculation
- Customer risk classification

### 4. Bulk Prediction
- Upload customer CSV files
- Generate multiple churn predictions
- View prediction results
- Download prediction reports

### 5. Model Insights
- Model evaluation
- Confusion matrix
- Feature importance analysis
- Identification of major churn drivers

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Interpretation | Permutation Feature Importance, SHAP |
| Visualization | Plotly, Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Version Control | Git, GitHub |

---

## Machine Learning Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Feature engineering and encoding
5. Model training
6. Model comparison using ROC-AUC
7. Model evaluation
8. Feature importance analysis
9. Interactive prediction application

### Models Implemented
- Logistic Regression
- Random Forest Classifier

The best-performing model is selected based on ROC-AUC performance.

---

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains 7,043 customer records and 21 original columns covering:

- Customer demographics
- Account information
- Internet and phone services
- Contract details
- Monthly and total charges
- Customer churn status

The dataset is used to analyze customer retention patterns and train machine learning models.

---

## Project Structure

```text
Customer-Churn-Prediction-Live-App/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── Telco-Customer-Churn.csv
│   └── cleaned_telco_churn.csv
│
├── notebooks/
│   └── eda.py
│
├── src/
│   ├── data_cleaning.py
│   ├── model_training.py
│   └── model_evaluation.py
│
├── models/
│   └── best_churn_model.pkl
│
├── reports/
│   ├── churn_distribution.png
│   ├── churn_by_contract.png
│   ├── monthly_charges_churn.png
│   ├── confusion_matrix.png
│   ├── feature_importance.csv
│   └── feature_importance.png
│
└── screenshots/
```

---

## Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/vaishnavijoshi438-oss/Customer-Churn-Prediction-Live-App.git

cd Customer-Churn-Prediction-Live-App
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

---

## Model Files

The trained model is stored in:

`models/best_churn_model.pkl`

If the model file is unavailable, generate it by running:

```bash
python src/data_cleaning.py
python src/model_training.py
python src/model_evaluation.py
```

---

## Business Impact

ChurnIQ demonstrates how machine learning can support customer retention decisions by:

- Identifying potentially high-risk customers.
- Understanding factors associated with customer churn.
- Supporting targeted retention strategies.
- Estimating revenue exposure.
- Enabling data-driven customer management.

**Note:** Revenue-at-risk values are estimates based on the dataset and model predictions. They are not guaranteed financial outcomes. The dataset is a public sample and does not represent actual business performance.

---

## Future Enhancements

- Advanced explainable AI integration using SHAP.
- Model performance monitoring.
- Enhanced customer segmentation.
- Automated prediction reporting.
- Improved interactive business intelligence features.

---

## Author

**Vaishnavi Joshi**

B.Sc. Data Science | Aspiring Data Analyst

- GitHub: [vaishnavijoshi438-oss](https://github.com/vaishnavijoshi438-oss)
- LinkedIn: [Vaishnavi Joshi](https://www.linkedin.com/in/vaishnavi-j1)

---

## License

This project is developed for educational, portfolio, and demonstration purposes.
