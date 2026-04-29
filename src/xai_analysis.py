import pandas as pd
import numpy as np
import shap
import pickle
import os
import matplotlib.pyplot as plt

def run_xai():
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    model_path = os.path.join(model_dir, 'best_model.pkl')
    data_path = os.path.join(model_dir, 'X_test.csv')
    
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        print("Model or test data not found. Run model_training.py first.")
        return
        
    print("Loading model and data for XAI...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    X_test = pd.read_csv(data_path)
    
    # We use a sample for SHAP to save time
    X_sample = shap.sample(X_test, 100)
    
    print("Calculating SHAP values...")
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # Ensure directory for plots
        plot_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dashboard', 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        
        # Global Summary Plot
        plt.figure()
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.savefig(os.path.join(plot_dir, 'shap_summary.png'), bbox_inches='tight')
        plt.close()
        print("SHAP summary plot saved.")
        
    except Exception as e:
        print(f"XAI calculation error (ensure model is tree-based for TreeExplainer): {e}")

if __name__ == "__main__":
    run_xai()
