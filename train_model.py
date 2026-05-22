import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

def main():
    # 1. Load dataset (CSV format)
    print("Loading dataset...")
    df = pd.read_csv('soil_data.csv')
    
    # 3. Create target labels based on EC
    # Safe: EC < 2 dS/m
    # At-Risk: 2-4 dS/m
    # Critical: > 4 dS/m
    print("Creating target labels...")
    def categorize_ec(ec_val):
        if ec_val < 2:
            return 'Safe'
        elif ec_val <= 4:
            return 'At-Risk'
        else:
            return 'Critical'
            
    df['Target'] = df['EC'].apply(categorize_ec)
    
    # Separate features and target
    X = df[['EC', 'Moisture', 'Temperature', 'pH']]
    y = df['Target']
    
    # 2. Perform data preprocessing
    print("Preprocessing data...")
    # Handle missing values using mean imputation
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    # Feature selection (Select top features based on ANOVA F-value)
    # Since EC perfectly predicts the target, it will have the highest score.
    selector = SelectKBest(score_func=f_classif, k='all')
    X_selected = selector.fit_transform(X_scaled, y)
    
    # 4. Split dataset (80% train, 20% test)
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    # 5 & 6. Train multiple ML models & Perform hyperparameter tuning
    print("Training models and tuning hyperparameters...")
    
    models = {
        'KNN': {
            'model': KNeighborsClassifier(),
            'params': {'n_neighbors': [3, 5, 7, 9]}
        },
        'Decision Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {'max_depth': [None, 3, 5, 7, 10]}
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {'n_estimators': [50, 100, 200], 'max_depth': [None, 3, 5, 7]}
        },
        'SVM': {
            'model': SVC(random_state=42),
            'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
        }
    }
    
    best_overall_model = None
    best_overall_accuracy = 0
    best_overall_name = ""
    
    results = {}
    best_estimators = {}
    
    # Train, tune, and evaluate each model
    for name, config in models.items():
        print(f"\\n--- Tuning {name} ---")
        grid = GridSearchCV(config['model'], config['params'], cv=5, n_jobs=-1, scoring='accuracy')
        grid.fit(X_train, y_train)
        
        best_model = grid.best_estimator_
        best_estimators[name] = best_model
        
        # 7. Evaluate models
        y_pred = best_model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        # using macro average for multi-class metrics
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'Best Params': grid.best_params_
        }
        
        print(f"Best Params: {grid.best_params_}")
        print(f"Accuracy: {acc:.4f}")
        print(f"Confusion Matrix:\\n{cm}")
        print(f"Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        
        # 8. Select best model (target accuracy: 85%+)
        # Prioritize Random Forest as the main model if accuracy is identical or better
        if acc > best_overall_accuracy or (acc == best_overall_accuracy and name == 'Random Forest'):
            best_overall_accuracy = acc
            best_overall_model = best_model
            best_overall_name = name

    print("\\n===========================================")
    print("Model Comparison:")
    for name, metrics in results.items():
        print(f"{name}: Accuracy = {metrics['Accuracy']:.4f}")
        
    print(f"\\nBest Model Selected: {best_overall_name} with Accuracy {best_overall_accuracy:.4f}")
    if best_overall_accuracy >= 0.85:
        print("Target accuracy of 85%+ achieved!")
    else:
        print("Model did not achieve 85%+ accuracy.")

    # 9. Save trained model using pickle
    # Save the pipeline components as well to be used in prediction
    pipeline = {
        'model': best_overall_model,
        'imputer': imputer,
        'scaler': scaler,
        'selector': selector
    }
    
    model_filename = "best_soil_model.pkl"
    with open(model_filename, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"\\nFinal pipeline saved to {model_filename}")

if __name__ == "__main__":
    main()
