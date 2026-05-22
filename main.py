import os
import pandas as pd
import numpy as np
import pickle
import gradio as gr
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore') # Suppress seaborn warnings in gradio

# ==========================================
# 1. Dataset Generation
# ==========================================
def generate_dataset(output_path='soil_data.csv', n_samples=1000):
    print("--- Generating Synthetic Dataset ---")
    ec = np.random.uniform(0, 8, n_samples)
    moisture = np.random.uniform(10, 50, n_samples)
    temperature = np.random.uniform(15, 45, n_samples)
    ph = np.random.uniform(5.0, 9.0, n_samples)

    df = pd.DataFrame({
        'EC': ec,
        'Moisture': moisture,
        'Temperature': temperature,
        'pH': ph
    })

    missing_moist_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    missing_temp_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
    df.loc[missing_moist_idx, 'Moisture'] = np.nan
    df.loc[missing_temp_idx, 'Temperature'] = np.nan

    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset saved to {output_path}\n")

# ==========================================
# 2. Model Training
# ==========================================
def train_model(data_path='soil_data.csv', model_filename='best_soil_model.pkl'):
    print("--- Training Machine Learning Model ---")
    df = pd.read_csv(data_path)
    
    def categorize_ec(ec_val):
        if ec_val < 2: return 'Safe'
        elif ec_val <= 4: return 'At-Risk'
        else: return 'Critical'
            
    df['Target'] = df['EC'].apply(categorize_ec)
    X = df[['EC', 'Moisture', 'Temperature', 'pH']]
    y = df['Target']
    
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    selector = SelectKBest(score_func=f_classif, k='all')
    X_selected = selector.fit_transform(X_scaled, y)
    
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    models = {
        'Decision Tree': {'model': DecisionTreeClassifier(random_state=42), 'params': {'max_depth': [None, 3, 5, 7]}},
        'Random Forest': {'model': RandomForestClassifier(random_state=42), 'params': {'n_estimators': [50, 100], 'max_depth': [None, 3, 5]}},
        'KNN': {'model': KNeighborsClassifier(), 'params': {'n_neighbors': [3, 5, 7]}},
        'SVM': {'model': SVC(random_state=42), 'params': {'C': [0.1, 1], 'kernel': ['linear', 'rbf']}}
    }
    
    best_overall_model = None
    best_overall_accuracy = 0
    best_overall_name = ""
    metrics_history = {}
    
    for name, config in models.items():
        grid = GridSearchCV(config['model'], config['params'], cv=5, n_jobs=-1, scoring='accuracy')
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        
        y_pred = best_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        metrics_history[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ConfusionMatrix': cm
        }
        
        if acc > best_overall_accuracy or (acc == best_overall_accuracy and name == 'Random Forest'):
            best_overall_accuracy = acc
            best_overall_model = best_model
            best_overall_name = name

    print(f"Best Model Selected: {best_overall_name} with Accuracy {best_overall_accuracy:.4f}")

    pipeline = {
        'model': best_overall_model,
        'imputer': imputer,
        'scaler': scaler,
        'selector': selector,
        'metrics_history': metrics_history,
        'best_overall_name': best_overall_name
    }
    
    with open(model_filename, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Final pipeline saved to {model_filename}\n")
    return pipeline

# ==========================================
# 3. Prediction & Gradio Interface
# ==========================================

def plot_model_comparison(metrics_history):
    names = list(metrics_history.keys())
    accuracies = [metrics_history[n]['Accuracy'] for n in names]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=names, y=accuracies, ax=ax, palette="viridis", hue=names, legend=False)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    for i, v in enumerate(accuracies):
        ax.text(i, v + 0.02, f"{v:.4f}", ha='center', fontweight='bold')
    plt.tight_layout()
    return fig

def plot_data_distributions(data_path='soil_data.csv'):
    df = pd.read_csv(data_path)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    sns.histplot(df['EC'], ax=axes[0, 0], kde=True, color='blue').set_title('EC Distribution')
    sns.histplot(df['Moisture'], ax=axes[0, 1], kde=True, color='green').set_title('Moisture Distribution')
    sns.histplot(df['Temperature'], ax=axes[1, 0], kde=True, color='red').set_title('Temperature Distribution')
    sns.histplot(df['pH'], ax=axes[1, 1], kde=True, color='purple').set_title('pH Distribution')
    plt.tight_layout()
    return fig

def launch_interface(model_filename='best_soil_model.pkl', data_path='soil_data.csv'):
    try:
        with open(model_filename, 'rb') as f:
            pipeline = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: {model_filename} not found.")
        return

    def predict_soil_status(ec, moisture, temperature, ph):
        if ph is None or str(ph).strip() == "":
            ph = np.nan
        else:
            try: ph = float(ph)
            except ValueError: ph = np.nan
                
        features_df = pd.DataFrame(
            [[ec, moisture, temperature, ph]], 
            columns=['EC', 'Moisture', 'Temperature', 'pH']
        )
        
        imputer = pipeline['imputer']
        scaler = pipeline['scaler']
        selector = pipeline['selector']
        model = pipeline['model']
        
        try:
            features_imputed = imputer.transform(features_df)
            features_scaled = scaler.transform(features_imputed)
            features_selected = selector.transform(features_scaled)
            
            prediction = model.predict(features_selected)[0]
            
            best_name = pipeline.get('best_overall_name', 'Unknown')
            metrics = pipeline.get('metrics_history', {}).get(best_name, {})
            model_acc = metrics.get('Accuracy', 'N/A')
            acc_str = f"{model_acc*100:.2f}%" if isinstance(model_acc, float) else model_acc
            
            confidence_str = ""
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features_selected)[0]
                confidence_str = f" | Confidence: {np.max(proba)*100:.2f}%"
            
            if prediction == 'Critical':
                alert_msg = "### 🚨 ⚠️ Flush field immediately ⚠️ 🚨"
            elif prediction == 'At-Risk':
                alert_msg = "### ⚠️ Warning: Soil is At-Risk. Monitor closely."
            else:
                alert_msg = "### ✅ Soil is Safe. No immediate action required."
                
            return f"Status: {prediction} (Accuracy: {acc_str}{confidence_str})", alert_msg
        except Exception as e:
            return f"Error during prediction: {str(e)}", ""

    with gr.Blocks(title="Soil Salinity Prediction Dashboard") as iface:
        gr.Markdown("# 🌱 Soil Salinity Prediction & Analysis Dashboard")
        
        with gr.Tabs():
            # Tab 1: Prediction
            with gr.Tab("Real-Time Prediction"):
                gr.Markdown("Enter the soil parameters below to predict if the soil is **Safe**, **At-Risk**, or **Critical** concerning salinity.")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Input Parameters")
                        ec_input = gr.Number(label="Electrical Conductivity (EC) [dS/m]", value=1.5, step=0.1)
                        moist_input = gr.Number(label="Moisture [%]", value=30.0, step=0.5)
                        temp_input = gr.Number(label="Temperature [°C]", value=25.0, step=0.5)
                        ph_input = gr.Textbox(label="pH (Optional)", placeholder="e.g. 6.5")
                        predict_btn = gr.Button("Predict Soil Status", variant="primary")
                        
                    with gr.Column():
                        gr.Markdown("### Prediction Results")
                        output_status = gr.Textbox(label="Condition")
                        output_alert = gr.Markdown()
                        
                predict_btn.click(
                    fn=predict_soil_status,
                    inputs=[ec_input, moist_input, temp_input, ph_input],
                    outputs=[output_status, output_alert]
                )
                
                gr.Markdown("---")
                gr.Markdown("### Parameter Guidelines:\n- **Safe:** EC < 2 dS/m\n- **At-Risk:** 2-4 dS/m\n- **Critical:** > 4 dS/m")

            # Tab 2: Performance
            with gr.Tab("Model Performance"):
                gr.Markdown("### Training Metrics & Comparison")
                best_name = pipeline.get('best_overall_name', 'Unknown')
                gr.Markdown(f"**Best Model Selected:** {best_name}")
                
                metrics_history = pipeline.get('metrics_history', {})
                if metrics_history:
                    df_metrics = pd.DataFrame(metrics_history).T.reset_index()
                    df_metrics.rename(columns={'index': 'Model'}, inplace=True)
                    # Exclude confusion matrix from data frame visual output
                    df_metrics_view = df_metrics.drop(columns=['ConfusionMatrix'])
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Dataframe(df_metrics_view, label="Model Metrics Overview")
                        with gr.Column():
                            comparison_fig = plot_model_comparison(metrics_history)
                            gr.Plot(comparison_fig, label="Accuracy Bar Chart")
                else:
                    gr.Markdown("⚠️ No metrics history found. Please delete 'best_soil_model.pkl' and re-run to re-train the model.")

            # Tab 3: Data Analysis
            with gr.Tab("Data Analysis"):
                gr.Markdown("### Dataset Feature Distributions")
                if os.path.exists(data_path):
                    dist_fig = plot_data_distributions(data_path)
                    gr.Plot(dist_fig, label="Data Histograms")
                else:
                    gr.Markdown("⚠️ Dataset file not found.")

    iface.launch(theme=gr.themes.Soft())

if __name__ == "__main__":
    data_file = 'soil_data.csv'
    model_file = 'best_soil_model.pkl'
    
    # 1. Generate data if it doesn't exist
    if not os.path.exists(data_file):
        generate_dataset(data_file)
        
    # 2. Train model if it doesn't exist
    if not os.path.exists(model_file):
        train_model(data_file, model_file)
        
    # 3. Launch UI
    print("--- Launching Web Interface ---")
    launch_interface(model_file, data_file)
