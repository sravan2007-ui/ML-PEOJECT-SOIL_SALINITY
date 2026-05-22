import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
import os

def main():
    # Load dataset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(script_dir, 'soil_data.csv'))
    
    def categorize_ec(ec_val):
        if ec_val < 2: return 'Safe'
        elif ec_val <= 4: return 'At-Risk'
        else: return 'Critical'
            
    df['Target'] = df['EC'].apply(categorize_ec)
    
    X = df[['EC', 'Moisture', 'Temperature', 'pH']]
    
    # Let's do a binary classification: 'Critical' vs Rest
    y = df['Target'].apply(lambda x: 1 if x == 'Critical' else 0)
    
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    lr = LogisticRegression(random_state=42)
    
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    
    y_score_rf = rf.predict_proba(X_test)[:, 1]
    y_score_lr = lr.predict_proba(X_test)[:, 1]
    
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_score_rf)
    roc_auc_rf = auc(fpr_rf, tpr_rf)
    
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_score_lr)
    roc_auc_lr = auc(fpr_lr, tpr_lr)
    
    # Plotting
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})')
    plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {roc_auc_rf:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve for Soil Salinity Prediction')
    plt.legend(loc="lower right")
    
    roc_path = os.path.join(script_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=300)
    print(f"RF AUC: {roc_auc_rf:.3f}, LR AUC: {roc_auc_lr:.3f}")
    
    # Plot feature importance
    importance = rf.feature_importances_
    features = ['EC', 'Moisture', 'Temperature', 'pH']
    plt.figure(figsize=(8, 5))
    plt.bar(features, importance, color='skyblue')
    plt.title('Feature Importance Analysis for Random Forest Model')
    plt.ylabel('Importance Score')
    
    feat_path = os.path.join(script_dir, 'feature_importance.png')
    plt.savefig(feat_path, dpi=300)

if __name__ == "__main__":
    main()
