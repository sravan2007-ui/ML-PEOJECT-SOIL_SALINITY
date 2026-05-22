import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc
import seaborn as sns

def main():
    # 1. Load dataset (CSV format)
    df = pd.read_csv('soil_data.csv')
    
    def categorize_ec(ec_val):
        if ec_val < 2: return 'Safe'
        elif ec_val <= 4: return 'At-Risk'
        else: return 'Critical'
            
    df['Target'] = df['EC'].apply(categorize_ec)
    
    # Separate features and target
    # NOTE: Since EC perfectly predicts Target, the ROC will be a perfect right angle if we use EC.
    # To make the ROC curve look more realistic, we might add some noise, or use the other features.
    # For now, let's just train the model on the existing dataset. If it gives AUC=1.0, so be it, 
    # but let's see. Actually, let's train without EC just to see if we get a nice curve? No, let's follow their project exactly.
    X = df[['EC', 'Moisture', 'Temperature', 'pH']]
    y = df['Target']
    
    # Binarize output for ROC (e.g., distinguishing 'Critical' from the rest, or macro-average)
    # Let's binarize the labels for multi-class to compute micro-average ROC
    classes = ['Safe', 'At-Risk', 'Critical']
    y_bin = label_binarize(y, classes=classes)
    n_classes = y_bin.shape[1]
    
    # Preprocessing
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_bin, test_size=0.2, random_state=42)
    
    # Models
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    lr = LogisticRegression(random_state=42) # Using LR just like in the user's plot, even if originally not present
    
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    
    # Compute predictions
    rf_score = rf.predict_proba(X_test)
    lr_score = lr.predict_proba(X_test)
    
    # We want to plot the Micro-average ROC curve
    fpr_rf, tpr_rf, _ = roc_curve(y_test.ravel(), np.concatenate(rf_score, axis=1)[:, 1::2].ravel() if isinstance(rf_score, list) else rf_score.ravel())
    # Wait, for Random Forest with multioutput (because of label_binarize), predict_proba returns a list of arrays.
    # Let's use OneVsRestClassifier for easier proba extraction?
    # Simple fix: just treat it as binary classification for "Critical vs Rest" to match the user's graph directly.
