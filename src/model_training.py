import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

def train_models():
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'processed', 'featured_student_data.csv')
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Run feature_engineering.py first.")
        return
        
    print("Loading data...")
    df = pd.read_csv(data_path)
    df.fillna(0, inplace=True)
    
    X = df.drop('at_risk', axis=1)
    y = df['at_risk']
    
    print("Splitting data 80/20...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
        'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
    }
    
    best_model_name = ""
    best_score = 0
    best_model = None
    
    print("\nTraining and evaluating models...")
    for name, model in models.items():
        print(f"--- {name} ---")
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        auc = roc_auc_score(y_test, y_proba)
        print(f"ROC-AUC: {auc:.4f}")
        
        if auc > best_score:
            best_score = auc
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with ROC-AUC {best_score:.4f}")
    
    # Save best model
    model_path = os.path.join(model_dir, 'best_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Model saved to {model_path}")
    
    # Save test set for XAI
    X_test.to_csv(os.path.join(model_dir, 'X_test.csv'), index=False)
    print("X_test saved for Explainability analysis.")

if __name__ == "__main__":
    train_models()
