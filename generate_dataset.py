import pandas as pd
import numpy as np
import os

# Define number of samples
n_samples = 1000

# 1. Generate features
# EC values: mostly between 0 and 8 dS/m to cover all classes
ec = np.random.uniform(0, 8, n_samples)
# Moisture values: 10% to 50%
moisture = np.random.uniform(10, 50, n_samples)
# Temperature values: 15C to 45C
temperature = np.random.uniform(15, 45, n_samples)
# pH values: 5.0 to 9.0
ph = np.random.uniform(5.0, 9.0, n_samples)

# Create DataFrame
df = pd.DataFrame({
    'EC': ec,
    'Moisture': moisture,
    'Temperature': temperature,
    'pH': ph
})

# 2. Add some missing values (for preprocessing step)
# Randomly set 5% of Moisture and Temperature to NaN
missing_moist_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
missing_temp_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)

df.loc[missing_moist_idx, 'Moisture'] = np.nan
df.loc[missing_temp_idx, 'Temperature'] = np.nan

# 3. Save to CSV
output_path = 'soil_data.csv'
df.to_csv(output_path, index=False)

print(f"Synthetic dataset with {n_samples} samples saved to {output_path}")
print("Sample data:")
print(df.head())
