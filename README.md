# Customer Churn Prediction and Business Intelligence Dashboard

An industry-level MBA analytics project that predicts telecom customer churn and translates the model output into business decisions, retention strategy, and Power BI/Tableau-ready datasets.

## Project Objective

This project helps a telecom business answer four high-value questions:

- Which customers are likely to churn?
- What factors are driving churn?
- Which segments create the highest revenue risk?
- What retention actions should leadership prioritize?

## Tools Used

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- xgboost when available, otherwise Gradient Boosting
- streamlit for an optional interactive app
- Power BI or Tableau for dashboarding

## Project Structure

```text
.
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── data/
├── notebooks/
├── outputs/
└── src/
```

## How to Run

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Optional: place the Telco dataset in `data/` as:

```text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

If the file is not present, the project generates a Telco-style synthetic dataset automatically.

4. Run the full pipeline.

```bash
python main.py
```

5. Optional: launch the Streamlit dashboard.

```bash
streamlit run app.py
```

## Outputs

The pipeline generates:

- `data/cleaned_data.csv`
- `outputs/predictions.csv`
- `outputs/dashboard_data.csv`
- `outputs/model_metrics.csv`
- `outputs/feature_importance.csv`
- `outputs/business_insights.txt`
- `outputs/figures/*.png`
- `outputs/models/best_churn_model.joblib`

## Machine Learning Workflow

The project compares:

- Logistic Regression with balanced class weights
- Random Forest with balanced class weights
- XGBoost if installed, otherwise scikit-learn Gradient Boosting

Model improvement includes:

- Class imbalance handling through class weights
- Cross-validation
- GridSearchCV hyperparameter tuning
- Precision, recall, F1-score, accuracy, and confusion matrix comparison

## Business Value

The dashboard-ready output enables decision-makers to:

- Prioritize high-risk and high-value customers
- Estimate annual revenue at risk
- Identify churn patterns by contract, tenure, internet service, and payment method
- Build retention campaigns around the strongest churn drivers
- Monitor churn risk as a recurring business KPI

## Recommended Power BI Dashboard Design

Page 1: Executive Overview

- KPI cards: Total Customers, Churn Rate, High-Risk Customers, Revenue at Risk, Average Monthly Charges
- Donut chart: Actual Churn Distribution
- Bar chart: Predicted Churn by Risk Segment
- Line or column chart: Churn Rate by Tenure Group

Page 2: Segment Risk Analysis

- Clustered bars: Churn Rate by Contract
- Clustered bars: Churn Rate by Internet Service
- Matrix: Contract x Payment Method with churn rate and revenue at risk
- Slicers: Gender, SeniorCitizen, Contract, InternetService, RiskSegment

Page 3: Revenue Protection

- Bar chart: Revenue at Risk by Segment
- Table: Top 50 customers by Churn_Probability and RevenueAtRisk
- Scatter plot: MonthlyCharges vs tenure, colored by RiskSegment

Page 4: Model Insights

- Feature importance chart
- Model leaderboard table
- Confusion matrix visual
- Business recommendation text box

## Business Insights Summary

Typical churn risk is highest among:

- Month-to-month contract customers
- Customers in the first 12 months
- Fiber optic internet customers
- Customers with higher monthly charges
- Customers using electronic check payments

Recommended actions:

- Convert monthly customers to annual plans using targeted offers
- Launch onboarding interventions during the first 90 days
- Provide high-charge customers with bundle optimization options
- Prioritize retention calls using `Churn_Probability` and `RevenueAtRisk`
- Offer loyalty credits for automatic payment adoption

## Interview Questions and Answers

**Q1. Why is recall important in churn prediction?**  
Recall measures how many actual churners the model identifies. In retention work, missing a likely churner can mean losing revenue, so recall is usually a critical metric.

**Q2. Why not use accuracy alone?**  
Churn datasets are often imbalanced. A model can show high accuracy by mostly predicting "No Churn" while failing to identify customers who are actually leaving.

**Q3. How did you handle categorical variables?**  
Categorical columns were encoded with OneHotEncoder inside a scikit-learn pipeline to prevent manual encoding errors and support new unseen categories.

**Q4. How did you handle class imbalance?**  
Logistic Regression and Random Forest use balanced class weights. The model is evaluated using recall and F1-score, not only accuracy.

**Q5. How does this project support business decisions?**  
It converts model probability into risk segments and revenue at risk, helping managers prioritize retention campaigns where business impact is highest.

**Q6. What would you improve in a real company setting?**  
I would add customer support tickets, complaint history, network quality, campaign exposure, competitor pricing, and customer satisfaction scores.

## Resume Description

Built an end-to-end customer churn analytics solution using Python, scikit-learn, and BI-ready exports. Performed EDA, feature engineering, model comparison, hyperparameter tuning, customer-level churn prediction, revenue-at-risk estimation, and business recommendation development for telecom retention strategy.
