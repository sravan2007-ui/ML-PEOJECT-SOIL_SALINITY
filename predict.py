import pickle
import numpy as np

def predict_soil_status(ec, moisture, temperature, ph=None):
    """
    10. Simulate real-time prediction
    """
    # If pH is not available (as per requirement it's optional), we can impute it with a default or NaN
    # The pipeline's imputer handles NaNs
    if ph is None:
        ph = np.nan
        
    # Input feature vector
    # Order must match the one used in training: ['EC', 'Moisture', 'Temperature', 'pH']
    features = np.array([[ec, moisture, temperature, ph]])
    
    # Load the saved pipeline
    model_filename = 'best_soil_model.pkl'
    try:
        with open(model_filename, 'rb') as f:
            pipeline = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: {model_filename} not found. Please run train_model.py first.")
        return
        
    imputer = pipeline['imputer']
    scaler = pipeline['scaler']
    selector = pipeline['selector']
    model = pipeline['model']
    
    # Preprocess the input
    features_imputed = imputer.transform(features)
    features_scaled = scaler.transform(features_imputed)
    features_selected = selector.transform(features_scaled)
    
    # Predict
    prediction = model.predict(features_selected)[0]
    
    print("--------------------------------------------------")
    print("Real-Time Soil Salinity Prediction")
    print("--------------------------------------------------")
    print(f"Input features -> EC: {ec} dS/m, Moisture: {moisture}%, Temp: {temperature}°C", end="")
    if not np.isnan(ph):
        print(f", pH: {ph}")
    else:
        print()
        
    print(f"Output -> Soil status: {prediction}")
    
    # 11. (Optional Advanced): Threshold-based alert system
    if prediction == 'Critical':
        print("\\n🚨 ⚠️ Flush field immediately ⚠️ 🚨")
    elif prediction == 'At-Risk':
        print("\\n⚠️ Warning: Soil is At-Risk. Monitor closely.")
    else:
        print("\\n✅ Soil is Safe. No immediate action required.")
    print("--------------------------------------------------\\n")

if __name__ == "__main__":
    # Simulate a few different scenarios
    print("Running Prediction Simulations:\\n")
    
    # Scenario 1: Safe Soil
    predict_soil_status(ec=1.5, moisture=30.0, temperature=25.0, ph=6.5)
    
    # Scenario 2: At-Risk Soil
    predict_soil_status(ec=3.2, moisture=20.0, temperature=30.0, ph=7.1)
    
    # Scenario 3: Critical Soil
    predict_soil_status(ec=5.5, moisture=15.0, temperature=35.0, ph=7.8)
    
    # Scenario 4: Missing pH
    predict_soil_status(ec=4.2, moisture=18.0, temperature=32.0)
