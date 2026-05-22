import gradio as gr
import pickle
import numpy as np

# Load the saved pipeline
model_filename = 'best_soil_model.pkl'
try:
    with open(model_filename, 'rb') as f:
        pipeline = pickle.load(f)
except FileNotFoundError:
    print(f"Error: {model_filename} not found. Please run train_model.py first.")
    pipeline = None

def predict_soil_status(ec, moisture, temperature, ph):
    if pipeline is None:
        return "Model not found. Please train the model first.", ""
        
    if ph is None or str(ph).strip() == "":
        ph = np.nan
    else:
        try:
            ph = float(ph)
        except ValueError:
            ph = np.nan
            
    # Input feature vector: ['EC', 'Moisture', 'Temperature', 'pH']
    features = np.array([[ec, moisture, temperature, ph]])
    
    imputer = pipeline['imputer']
    scaler = pipeline['scaler']
    selector = pipeline['selector']
    model = pipeline['model']
    
    try:
        # Preprocess the input
        features_imputed = imputer.transform(features)
        features_scaled = scaler.transform(features_imputed)
        features_selected = selector.transform(features_scaled)
        
        # Predict
        prediction = model.predict(features_selected)[0]
        
        alert_msg = ""
        if prediction == 'Critical':
            alert_msg = "### 🚨 ⚠️ Flush field immediately ⚠️ 🚨"
        elif prediction == 'At-Risk':
            alert_msg = "### ⚠️ Warning: Soil is At-Risk. Monitor closely."
        else:
            alert_msg = "### ✅ Soil is Safe. No immediate action required."
            
        return f"Status: {prediction}", alert_msg
    except Exception as e:
        return f"Error during prediction: {str(e)}", ""

# Define the Gradio interface
with gr.Blocks(title="Soil Salinity Prediction") as iface:
    gr.Markdown("# 🌱 Soil Salinity Prediction System")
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
    gr.Markdown("""### Parameter Guidelines:
- **Safe:** EC < 2 dS/m
- **At-Risk:** 2-4 dS/m
- **Critical:** > 4 dS/m
""")

if __name__ == "__main__":
    iface.launch(theme=gr.themes.Soft())
