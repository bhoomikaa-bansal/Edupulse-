# EduPulse — At-Risk Student Early Warning System

**End-to-End Machine Learning Research Project | Academic & Resume-Grade**

## Overview
Built an end-to-end predictive analytics pipeline on the OULAD dataset (32,000+ students, 10M+ LMS interactions) to identify at-risk students as early as Week 3 of the semester. Designed a SQLite relational schema and SQL join queries to unify 5 data tables. Engineered 15+ time-series behavioral features including engagement trend slopes and assessment submission patterns. Trained and compared 5 ML models (Logistic Regression, Decision Tree, Random Forest, XGBoost, MLP) with SMOTE oversampling and GridSearchCV tuning, achieving 87% ROC-AUC. Applied SHAP and LIME for model explainability. Deployed a multi-page Streamlit dashboard enabling educators to monitor student risk scores, view individual prediction explanations, and receive early intervention recommendations.

## Tech Stack
- **Data Engineering:** Python, Pandas, SQLite, SQL
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM, Imbalanced-learn
- **Deep Learning:** TensorFlow
- **Explainability:** SHAP, LIME
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit

## Setup Instructions
1. Clone the repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate the virtual environment.
4. Install dependencies: `pip install -r requirements.txt`
5. Download the dataset: `python src/download_dataset.py`
6. Run the dashboard: `streamlit run dashboard/app.py`
